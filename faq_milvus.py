"""
FAQ + Milvus 融合问答集成模块
=====================
问答统一入口，融合两套已测试通过的子系统：

1. FAQ 快速通道（retrieval.bm25_search）
   Redis 精确命中 → BM25 相似度打分 → MySQL 答案，零 LLM 成本
2. RAG 深度通道（rag_qa.core.rag_system）
   FAQ 未命中（低于置信阈值）时自动降级：
   意图分类 → 检索策略选择（直接/子查询/假设问题）→ Milvus 混合检索 + 重排序 → 大模型生成

支持学科过滤 source_filter（ai / java / ...）：
FAQ 与 RAG 两侧的检索范围同时被限定在该学科内。
"""
import numpy as np
from rank_bm25 import BM25Okapi

from base.logger import logger
from rag_qa.core.rag_system import RAGSystem
from mysql_qa.retrieval.bm25_search import BM25Search
from util.preprocess import pre_process


class FAQMilvusQA:
    """FAQ（MySQL+Redis+BM25）与 Milvus RAG 融合问答系统"""

    def __init__(self):
        logger.info("初始化 FAQ + Milvus 融合问答系统...")
        # 1. FAQ 检索引擎（全量问题，无学科过滤时的快速通道）
        self.faq = BM25Search()
        # 2. RAG 检索引擎（Milvus + BGE-M3 + Reranker + 大模型）
        self.rag = RAGSystem()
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

    # ====================== 融合问答统一入口 ======================
    def answer(self, query, source_filter=None, threshold=0.85):
        """
        融合问答统一入口：FAQ 优先，未命中自动转 RAG
        :param query: 用户问题
        :param source_filter: 学科过滤（ai/java/...），FAQ 与 RAG 同时生效
        :param threshold: FAQ 置信阈值，低于该值判定为未命中并转 RAG
        :return: 答案字符串
        """
        if not query or not query.strip():
            return "请输入有效的问题~"
        query = query.strip()

        # ====================== 1. FAQ 快速通道 ======================
        if source_filter:
            answer, need_llm = self._faq_search_filtered(query, source_filter, threshold)
        else:
            answer, need_llm = self.faq.search(query, threshold=threshold)
            answer = self._normalize_answer(answer)

        if not need_llm and answer:
            logger.info(f"FAQ 命中，直接返回答案：{query}")
            return answer

        # ====================== 2. FAQ 未命中 → RAG 深度通道 ======================
        logger.info(f"FAQ 未命中，转入 RAG 流程：{query}")
        return self.rag.generate_answers(query=query, source_filter=source_filter)


if __name__ == '__main__':
    qa = FAQMilvusQA()

    # 测试1：FAQ 库中的真实问题（应命中 FAQ 通道，直接返回）
    faq_query = qa.faq.original_questions[0]
    print(f"用户问题：{faq_query}")
    print("=" * 80)
    print(f"系统回答：\n{qa.answer(faq_query)}")
    print("=" * 80)

    # 测试2：FAQ 未命中的专业问题（应转入 RAG，限定 java 学科）
    rag_query = "AI智能应用学科的课程目录是怎样的"
    print(f"用户问题：{rag_query}")
    print("=" * 80)
    print(f"系统回答：\n{qa.answer(rag_query, source_filter='java')}")
