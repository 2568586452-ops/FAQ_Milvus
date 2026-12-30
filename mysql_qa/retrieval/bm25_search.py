import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from base.logger import logger
from mysql_qa.db import mysql_client
from mysql_qa.cache import redis_client
from util.preprocess import pre_process
# 需要完成向量化检索创建类
class BM25Search:
#     构造方法,完成redis和mysql的🔗
         def __init__(self):
             try:
                 self.mysql_client = mysql_client.SQLClient()
                 self.redis_client = redis_client.RedisClient()
                 #              定义原始问题列表
                 self.original_questions = None
                 #              定义切分问题列表
                 self.tokenized_questions = None
                 self.bm25_model = None
                 self._load()
             except Exception as e:
                 logger.error(f"bm25的sql与redis初始化出错了：{e}")
#     bm25初始化操作，不允许外部调用，查找redis没有查找SQL并完成缓存闭环
         def _load(self):
           try:
               original_key = "qa_original_questions"
               tokenized_key = "qa_tokenized_questions"
               self.original_questions = self.redis_client.get_data(original_key)
               self.tokenized_questions = self.redis_client.get_data(tokenized_key)
               if not self.original_questions or not self.tokenized_questions:
                   self.original_questions = self.mysql_client.fetch_questions()
                   self.tokenized_questions = [pre_process(question) for question in self.original_questions]
               self.redis_client.set_data("qa_original_questions", self.original_questions)
               self.redis_client.set_data("qa_tokenized_questions", self.tokenized_questions)
               self.bm25_model = BM25Okapi(self.tokenized_questions)
               logger.info("BM25初始化完成...")
           except Exception as e:
               logger.error(f"BM25初始化出错了{e}")

#     bm25检索
         def search(self,query,threshold=0.85):
#              用户精准命中问题---不需要jieba分词BM25打分
               answer = self.redis_client.get_answer(query)
               if answer:
                   return answer,False
               # 未命中分词检索
               score_list = self.bm25_model.get_scores(pre_process(query))
               soft_list = self.softmax(score_list)
               idx = np.argmax(soft_list)
               best_score = np.nanmax(soft_list)
#                阈值判断
               if best_score < threshold:
                   logger.info(f"FAQ未命中，置信阈值{best_score}")
                   return "FAQ匹配失败",True
               else:
                   # 分数大于阈值，拿到原始问题做查询
                   query = self.original_questions[idx]
                   redis_answer = self.redis_client.get_answer(query)
                   if redis_answer:
                    logger.info(f"redis缓存命中问题:{query}，置信阈值{best_score}")
                    return redis_answer,False
                   else:
#                    数据库查找
                    mysql_answer = self.mysql_client.fetch_answers(query)
                    self.redis_client.set_data(f"answer:{query}",mysql_answer)
                    logger.info(f"mysql命中问题:{query}")
                    return mysql_answer,False


         def softmax(self, scores):
          temperature = 1
          scores = np.array(scores) / temperature
          exp_scores = np.exp(scores - np.max(scores))
          return exp_scores / exp_scores.sum()






if __name__ == '__main__':
    # example = BM25Search()
    bm25 = BM25Search()
    answer, need_llm = bm25.search("isalnum为什么能通过中文")
    if answer:
        print(f"FAQ答案：{answer}")
    if need_llm:
        print("FAQ没有结果，需要执行LLM的RAG")