"""
FAQ + Milvus 融合问答集成模块
=====================
问答统一入口，融合两套已测试通过的子系统：

1. FAQ 快速通道（mysql_qa.retrieval.bm25_search）
   Redis 精确命中 → BM25 相似度打分 → MySQL 答案，零 LLM 成本
2. RAG 深度通道（rag_qa.core.rag_system）
   FAQ 未命中（低于置信阈值）时自动降级：
   意图分类 → 检索策略选择（直接/子查询/假设问题）→ Milvus 混合检索 + 重排序 → 大模型流式生成

支持学科过滤 source_filter（ai / java / ...）：
FAQ 与 RAG 两侧的检索范围同时被限定在该学科内。

支持会话记忆 session_id（多轮对话）：
- 传入 session_id 时：先加载该会话最近 5 轮历史（conversations 表），
  作为上下文交给 RAG 大模型（指代消解等），问答结束后自动落库；
- 不传 session_id 时：单轮问答，不读写历史。
- session_id 测试阶段手动传入，后续由前端下发。

对外接口：
- stream_answer()  流式入口（生成器，逐块产出答案文本，适合 Web/SSE）
                   FAQ 命中时模拟流式打字效果（faq_stream=False 可关闭）
- answer()         非流式入口（内部收集流式结果，返回完整字符串，兼容旧调用）
"""
import time

import numpy as np
from rank_bm25 import BM25Okapi

from base.logger import logger
from mysql_qa.db.mysql_client import SQLClient
from mysql_qa.retrieval.bm25_search import BM25Search
from rag_qa.core.rag_system import RAGSystem
from util.preprocess import pre_process

# FAQ 命中时模拟流式输出参数（打字机效果）
FAQ_STREAM_CHUNK_SIZE = 5  # 每次产出的字符数
FAQ_STREAM_DELAY = 0.02    # 相邻两块之间的间隔（秒）


class FAQMilvusQA:
    """FAQ（MySQL+Redis+BM25）与 Milvus RAG 融合问答系统"""

    def __init__(self):
        logger.info("初始化 FAQ + Milvus 融合问答系统...")
        # 1. FAQ 检索引擎（全量问题，无学科过滤时的快速通道）
        self.faq = BM25Search()
        # 2. RAG 检索引擎（Milvus + BGE-M3 + Reranker + 大模型）
        self.rag = RAGSystem()
        # 3. MySQL 客户端（conversations 表，会话记忆存取）
        #    session_id 测试阶段手动传入，后续由前端下发
        self.mysql_client = SQLClient()
        # 学科 -> 过滤后 FAQ 索引 的懒加载缓存
        self._subject_faq_cache = {}
        logger.info("融合问答系统初始化完成")

    # ====================== FAQ 学科过滤支持 ======================
    def _load_subject_questions(self):
        """
        从 jpkb 表读取 学科 -> 问题列表 映射（复用 FAQ 模块的 MySQL 连接）
        :return: {subject_name: [question, ...]}
        """
        try:
            with self.faq.mysql_client.connection.cursor() as cursor:
                cursor.execute('SELECT subject_name, question FROM jpkb')
                rows = cursor.fetchall()
        except Exception as e:
            logger.error(f"读取学科-问题映射失败: {e}")
            return {}
        subject_map = {}
        for row in rows:
            subject_map.setdefault(row['subject_name'], []).append(row['question'])
        return subject_map

    def _get_subject_faq(self, subject):
        """
        获取指定学科的过滤后 FAQ 检索组件（懒加载 + 缓存）
        :return: {"questions": [...], "model": BM25Okapi} / None（该学科无FAQ数据）
        """
        if subject in self._subject_faq_cache:
            return self._subject_faq_cache[subject]

        questions = self._load_subject_questions().get(subject, [])
        if not questions:
            logger.warning(f"FAQ 库中无学科 [{subject}] 的问题，FAQ 检索将直接未命中")
            self._subject_faq_cache[subject] = None
            return None

        tokenized_questions = [pre_process(q) for q in questions]
        index = {
            "questions": questions,
            "model": BM25Okapi(tokenized_questions),
        }
        self._subject_faq_cache[subject] = index
        return index

    def _faq_search_filtered(self, query, subject, threshold):
        """
        学科过滤版 FAQ 检索（与 BM25Search.search 逻辑一致，仅限定学科问题集合）
        :return: (answer, need_llm) —— need_llm=True 表示未命中，需要转入 RAG
        """
        index = self._get_subject_faq(subject)
        if index is None:
            return "FAQ匹配失败", True

        questions = index["questions"]
        # 1. 与学科内某条问题完全一致 → 直接查答案
        if query in questions:
            return self._fetch_faq_answer(query)

        # 2. BM25 打分 + softmax + 阈值判断
        score_list = index["model"].get_scores(pre_process(query))
        soft_list = self.faq.softmax(score_list)
        best_idx = int(np.argmax(soft_list))
        best_score = float(np.nanmax(soft_list))
        if best_score < threshold:
            logger.info(f"FAQ[{subject}]未命中，置信阈值{best_score:.4f}")
            return "FAQ匹配失败", True

        matched_question = questions[best_idx]
        logger.info(f"FAQ[{subject}]命中问题:{matched_question}，置信阈值{best_score:.4f}")
        return self._fetch_faq_answer(matched_question)

    def _fetch_faq_answer(self, question):
        """
        复用 FAQ 模块的 Redis/MySQL 答案查询与缓存闭环
        :return: (answer, need_llm) —— 查不到答案时视为未命中
        """
        answer = self.faq.redis_client.get_answer(question)
        if answer:
            logger.info(f"redis缓存命中问题:{question}")
            return self._normalize_answer(answer), False

        answer = self.faq.mysql_client.fetch_answers(question)
        if not answer:
            logger.warning(f"FAQ 问题 [{question}] 未查询到答案")
            return "FAQ匹配失败", True
        self.faq.redis_client.set_data(f"answer:{question}", answer)
        logger.info(f"mysql命中问题:{question}")
        return self._normalize_answer(answer), False

    @staticmethod
    def _normalize_answer(answer):
        """FAQ 答案可能是多行列表，统一转为字符串"""
        if isinstance(answer, list):
            return "\n".join(str(a) for a in answer)
        return str(answer)

    @staticmethod
    def _simulate_stream(text):
        """
        将整段文本切成小块并加延时产出，模拟大模型流式打字效果
        （FAQ 答案来自缓存/数据库，本身无流式来源）
        """
        for i in range(0, len(text), FAQ_STREAM_CHUNK_SIZE):
            yield text[i:i + FAQ_STREAM_CHUNK_SIZE]
            time.sleep(FAQ_STREAM_DELAY)

    # ====================== 会话记忆（多轮对话） ======================
    def _load_history(self, session_id):
        """加载指定会话最近几轮历史；session_id 为空时返回空列表。"""
        if not session_id:
            return []
        try:
            history = self.mysql_client.fetch_recent_history(session_id)
            logger.info(f"会话[{session_id}]加载历史 {len(history)} 轮")
            return history
        except Exception as e:
            logger.error(f"会话[{session_id}]历史加载失败: {e}")
            return []

    def _save_turn(self, session_id, query, answer):
        """保存一轮问答到会话记忆；session_id 为空或保存失败时不中断主流程。"""
        if not session_id:
            return
        try:
            self.mysql_client.update_session_history(session_id, query, answer)
            logger.info(f"会话[{session_id}]已保存问答记录")
        except Exception as e:
            logger.error(f"会话[{session_id}]保存问答失败: {e}")

    # ====================== 融合问答统一入口 ======================
    def stream_answer(self, query, session_id=None, source_filter=None,
                      threshold=0.85, faq_stream=True):
        """
        融合问答流式入口（生成器）：逐块产出答案文本
        - FAQ 命中：模拟流式打字效果逐块产出（切小块 + 延时）
        - FAQ 未命中：逐块透传 RAG 大模型的流式输出（结合会话历史理解指代等上下文）
        每次问答结束后自动写入会话记忆（conversations 表，保留最近 5 轮）
        :param query: 用户问题
        :param session_id: 会话ID，多轮对话记忆的标识；None 表示单轮问答（不读写历史）。
                           测试阶段手动传入，后续由前端下发
        :param source_filter: 学科过滤（ai/java/...），FAQ 与 RAG 同时生效
        :param threshold: FAQ 置信阈值，低于该值判定为未命中并转 RAG
        :param faq_stream: FAQ 命中时是否模拟流式（False 则一次性产出完整答案）
        :yield: 答案文本块
        """
        if not query or not query.strip():
            yield "请输入有效的问题~"
            return
        query = query.strip()

        # 加载会话历史（多轮记忆），供 RAG 生成时做上下文理解
        history = self._load_history(session_id)

        # ====================== 1. FAQ 快速通道 ======================
        if source_filter:
            answer, need_llm = self._faq_search_filtered(query, source_filter, threshold)
        else:
            answer, need_llm = self.faq.search(query, threshold=threshold)
            answer = self._normalize_answer(answer)

        if not need_llm and answer:
            logger.info(f"FAQ 命中，直接返回答案：{query}")
            self._save_turn(session_id, query, answer)
            if faq_stream:
                yield from self._simulate_stream(answer)
            else:
                yield answer
            return

        # ====================== 2. FAQ 未命中 → RAG 深度通道（流式透传） ======================
        logger.info(f"FAQ 未命中，转入 RAG 流程：{query}")
        answer_parts = []
        for chunk in self.rag.generate_answers(query=query, source_filter=source_filter,
                                               history=history):
            answer_parts.append(chunk)
            yield chunk
        # 流式结束后保存本轮问答（FAQ 通道在命中时已保存）
        self._save_turn(session_id, query, "".join(answer_parts))

    def answer(self, query, session_id=None, source_filter=None, threshold=0.85):
        """
        融合问答非流式入口：内部收集流式结果，返回完整答案字符串
        （兼容旧调用；需要逐块输出时请使用 stream_answer）
        :param query: 用户问题
        :param session_id: 会话ID（多轮记忆；None 表示单轮问答），测试阶段手动传入
        :param source_filter: 学科过滤（ai/java/...），FAQ 与 RAG 同时生效
        :param threshold: FAQ 置信阈值，低于该值判定为未命中并转 RAG
        :return: 完整答案字符串
        """
        # faq_stream=False：非流式入口无需模拟打字延时
        return "".join(
            self.stream_answer(query, session_id=session_id, source_filter=source_filter,
                               threshold=threshold, faq_stream=False)
        )


if __name__ == '__main__':
    qa = FAQMilvusQA()

    # 测试阶段手动指定会话ID（后续由前端下发）
    session_id = "test-session-001"

    # 测试1：FAQ 库中的真实问题（应命中 FAQ 通道，并写入会话记忆）
    faq_query = qa.faq.original_questions[0]
    print(f"用户问题：{faq_query}")
    print("=" * 80)
    print("系统回答（流式）：")
    for chunk in qa.stream_answer(faq_query, session_id=session_id):
        print(chunk, end="", flush=True)
    print("\n" + "=" * 80)

    # 测试2：FAQ 未命中的专业问题（应转入 RAG 流式输出，限定 java 学科）
    rag_query = "AI智能应用学科的课程目录是怎样的"
    print(f"用户问题：{rag_query}")
    print("=" * 80)
    print("系统回答（流式）：")
    for chunk in qa.stream_answer(rag_query, session_id=session_id, source_filter='java'):
        print(chunk, end="", flush=True)
    print("\n" + "=" * 80)

    # 测试3：查看会话记忆是否落库（应包含上面 2 轮问答）
    print("会话记忆（最近5轮）：")
    for turn in qa.mysql_client.fetch_recent_history(session_id):
        print(f"  Q: {turn['question'][:40]}")
        print(f"  A: {turn['answer'][:40]}")
    print("=" * 80)
