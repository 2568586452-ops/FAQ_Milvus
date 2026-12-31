from langchain.chat_models import init_chat_model

from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.strategy_selector import StrategySelector
from rag_qa.core.vector_store import VectorStore


class RAGSystem:
    """
    RAG 智能问答主系统
    功能：
    1. 问题分类（通用知识 / 专业咨询）
    2. 专业问题 → 向量库检索 + 重排序
    3. 通用问题 → 直接回答
    """

    def __init__(self):
        logger.info("初始化 RAG 智能问答系统...")

        # 1. 初始化问题分类器（BERT 微调模型）
        self.classifier = QueryClassifier()
        logger.info("问题分类器加载完成")

        # 2. 初始化向量存储（Milvus + BGE-M3 + Reranker）
        self.vector_store = VectorStore()
        logger.info("向量检索引擎加载完成")

        # 3. 初始化大模型
        self.llm = init_chat_model(
            model=config.LLM_MODEL,
            temperature=0.1  # 低温度，保证答案专业、稳定
        )
        logger.info("大模型初始化完成")
        self.ss = StrategySelector()

    def generate_answers(self, query, source_filter=None, history=None):
        """问答请求：意图分类 → 检索（专业问题）→ 大模型生成

        :param history: 会话历史 [{"question": ..., "answer": ...}]（时间正序），
                        用于多轮对话中的上下文理解；None 表示单轮问答
        """
        if not query or len(query.strip()) == 0:
            return "请输入有效的问题~"

        # 先意图识别分类：通用知识 / 专业咨询
        query_kind = self.classifier.predict_category(query.strip())
        if query_kind == "通用知识":
            # 通用问题无需检索，直接交给大模型回答
            context = ""
        else:
            # 专业问题 → 混合检索 + 重排序，结果形如 [(分数, Document), ...]
            # documents = self.vector_store.hybrid_search_with_reranker(query, source_filter=source_filter)
            documents = self.ss.strategy_select(query=query, source_filter=source_filter)
            if documents:
                context = "\n\n".join([doc[1].page_content for doc in documents])
                logger.info(f"检索到 {len(documents)} 条有效参考内容")
            else:
                logger.warning("向量库未检索到相关内容")
                context = "未找到相关专业知识"

        prompt = RAGPrompts.rag_prompt().format(context=context,
                                                history=self._format_history(history),
                                                question=query,
                                                phone=config.CUSTOMER_SERVICE_PHONE)
        logger.debug(f"最终发送大模型提示词: {prompt[:300]}...")
        # ====================== 3. 调用大模型生成答案 ======================
        try:
            # 流式返回
            for chunk in self.llm.stream(prompt):
                if chunk.content:
                    yield chunk.content

        except Exception as e:
            logger.error(f"LLM 流式错误: {e}")
            yield f"抱歉，处理出错，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"

    @staticmethod
    def _format_history(history):
        """把会话历史格式化为提示词文本；空历史返回空串。"""
        if not history:
            return ""
        lines = []
        for turn in history:
            lines.append(f"用户：{turn.get('question', '')}")
            lines.append(f"助手：{turn.get('answer', '')}")
        return "\n".join(lines)
if __name__ == '__main__':
    unique_docs = RAGSystem()
    # 测试专业问题
    # test_query = "AI智能应用学科的课程目录是怎样的"
    # final_answer = unique_docs.generate_answers(query=test_query,source_filter="java")
    #
    # print(f"用户问题：{test_query}")
    # print("=" * 80)
    # print(f"系统回答：\n{final_answer}")
    # 测试三种策略都会自动走
    #answer = rag_system.generate_answer(query="AI智能应用学科的课程目录是怎样的")# 直接检索
    #answer = rag_system.generate_answer(query="人工智能学科和AI智能应用学科区别是什么") # 子查询检索
    answer = unique_docs.generate_answers(query="人工智能学科在教育领域的应用有哪些？")  # 假设问题检索
    print("系统回答（流式）：")
    for chunk in answer:
        print(chunk, end="", flush=True)
    print()