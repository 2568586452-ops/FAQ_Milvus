from mysql_qa.retrieval.bm25_search import BM25Search
# 主程序测试入口
class FAQSystem:
    def index(self,query):
        self.bm25_search = BM25Search()
        answer,llm = self.bm25_search.search(query)
        if llm:
            answer = None
            return answer
        else:
            return answer

if __name__ == '__main__':
    FAQSystem = FAQSystem()
    print("===========   主程序测试入口 | Exit   ============")
    while True:
        query = input("您的问题是：")
        print(FAQSystem.index(query))
        if query == "exit":
            break
