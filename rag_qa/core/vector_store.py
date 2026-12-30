import hashlib
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType
from rag_qa.core.document_processer import process_documents
from base.config import Config
from base.logger import logger
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
# 加载项目全局配置
conf = Config()


class VectorStore:
    """
    向量存储管理类
    封装 Milvus 连接、BGE-M3 模型初始化、集合自动创建、索引构建逻辑
    """

    def __init__(self):
        """
        构造方法：执行完整初始化流程
        1. 加载本地 BGE-M3 混合嵌入模型
        2. 建立 Milvus 连接，自动创建目标数据库并切换
        3. 检测集合，不存在则自动创建 Schema + 稠密/稀疏索引
        """
        # ---------------------- 1. 初始化 BGE-M3 混合嵌入模型 ----------------------
        # 本地BGE-M3模型存放路径
        bge_m3_model_path = r"D:\embedding\bge-m3"

        # 实例化混合向量模型，同时支持稠密向量、稀疏向量输出
        self.embedding = BGEM3EmbeddingFunction(model_name_or_path=bge_m3_model_path)
        logger.info("BGE-M3 混合嵌入模型初始化完成")

        # ---------------------- 2. Milvus 连接 + 数据库管理 ----------------------
       # 创建Milvus客户端连接
        self.client = MilvusClient(
            uri=conf.MILVUS_URI
        )
        logger.info(f"Milvus 基础连接成功")

        target_db = conf.MILVUS_DATABASE_NAME
        db_list = self.client.list_databases()
        # 判断数据库是否存在，不存在自动新建
        if target_db not in db_list:
            self.client.create_database(target_db)
            logger.info(f"数据库 {target_db} 不存在，自动创建完成")

        # 切换到业务目标数据库
        self.client.using_database(target_db)
        logger.info(f"已切换至数据库: {target_db}")

        # ---------------------- 3. 自动创建向量集合与索引 ----------------------
        self.create_collection()
        # ---------------------- 4. 初始化重排序模型 ----------------------
        bge_reranker_path = r"D:\embedding\bge-reranker-large"
        self.reranker = CrossEncoder(bge_reranker_path)
        logger.info("BGE-Reranker 重排序模型初始化完成")


    def create_collection(self):
        """
        创建Milvus向量集合
        逻辑：集合不存在才创建，避免重复初始化
        内容：定义数据表Schema、字段含义、稠密向量索引、稀疏向量索引
        """
        coll_name = conf.MILVUS_COLLECTION_NAME
        if not self.client.has_collection(coll_name):
            # 创建表结构：关闭自动主键，开启动态字段支持
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)

            # 主键：文本切块唯一标识（MD5生成）
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=100,
                description="文本切块唯一ID"
            )
            # 子块文本：用于检索匹配的最小文本单元
            schema.add_field(
                field_name="text",
                datatype=DataType.VARCHAR,
                max_length=65535,
                description="文本子块内容"
            )
            # BGE-M3输出稠密向量：捕捉语义信息
            schema.add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=self.embedding.dim['dense'],
                description="BGE-M3稠密语义向量"
            )
            # BGE-M3输出稀疏向量：捕捉关键词词项特征
            schema.add_field(
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
                description="BGE-M3稀疏词向量"
            )
            # 父子分块关联：子块归属的父文档ID
            schema.add_field(
                field_name="parent_id",
                datatype=DataType.VARCHAR,
                max_length=100,
                description="父文本块ID，实现父子块关联"
            )
            # 父块完整原文：RAG回答生成时读取完整上下文
            schema.add_field(
                field_name="parent_content",
                datatype=DataType.VARCHAR,
                max_length=65535,
                description="父文本完整原文"
            )
            # 学科标签：检索时用作条件过滤
            schema.add_field(
                field_name="source",
                datatype=DataType.VARCHAR,
                max_length=50,
                description="学科/数据源名称，用于检索过滤"
            )
            # 入库时间戳：用于数据生命周期管理
            schema.add_field(
                field_name="timestamp",
                datatype=DataType.VARCHAR,
                max_length=50,
                description="文档入库时间戳"
            )

            # 索引配置容器，批量定义多个向量索引
            index_params = self.client.prepare_index_params()

            # ========== 稠密向量索引：IVF_FLAT 倒排索引 ==========
            # nlist：聚类分组数量，用于加速检索
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )

            # ========== 稀疏向量索引：稀疏倒排索引 ==========
            # drop_ratio_build：建索引时裁剪每条向量权重最低20%弱特征，减少内存占用
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            # 执行创建集合 + 自动构建索引
            self.client.create_collection(
                collection_name=coll_name,
                schema=schema,
                index_params=index_params
            )
            logger.info(f"向量集合创建成功: {coll_name}")
        else:
            logger.info(f"向量集合已存在，无需重复创建: {coll_name}")

    def add_documents(self, documents):
        """ 将文档向量化之后存储到Milvus """
#         拿到documents中的文本
        doc_text = [doc.page_content for doc in documents]
#         将文本向量化
        embedding_text = self.embedding(doc_text)
#         整理格式准备存储并存入提前定义的空列表
        data = []
        for i,doc in enumerate(documents):
#             md5根据内容重塑id,md5只能处理字节码，所以先转字节，hashlib用于把任意字节数据映射成固定长度摘要
#             hexdigest()用于把哈希计算拿到的原始二进制摘要转换成32位16进制字符串
              hash_id = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
#             处理稀疏向量,先定义一个空字典用来存放遍历出来的稀疏向量
              sparse_empty = {}
              # 向量化后返回的排序，和原文档排序一致，所以直接用遍历doc的索引即可
              sparse_content = embedding_text["sparse"][i]
              for index,val in zip(sparse_content.col,sparse_content.data):
                  sparse_empty[int(index)] = float(val)
#                 整理好格式准备封装进data
              data.append({
                "id": hash_id,
                 "text": doc.page_content,
                  "dense_vector": embedding_text['dense'][i],  # 稠密向量
                  "sparse_vector": sparse_empty,  # 稀疏向量
                  "parent_id": doc.metadata["parent_id"],
                  "parent_content": doc.metadata["parent_content"],
                  "source": doc.metadata.get("source", "unknown"),
                  "timestamp": doc.metadata.get("timestamp", "unknown"),
              })
        if data:
            self.client.upsert(collection_name=conf.MILVUS_COLLECTION_NAME, data=data)
            logger.info(f"已插入或更新 {len(data)} 个文档")

#           用户提问向量化
    def hybrid_search_with_reranker(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        """
        混合检索（稠密+稀疏）+ 加权融合 + BGE重排序 + 父块去重
        :param query: 用户问题
        :param k: 初步召回数量
        :param source_filter: 学科过滤
        :return: 重排后父块列表
        """
#         生成查询向量--稠密
        embedding_results = self.embedding([query])
        dense_q= embedding_results["dense"][0]
#         生成查询向量--稀疏
        sparse_q = {}
        row = embedding_results['sparse'][[0]]
        for idx, val in zip(row.indices, row.data):
            sparse_q[idx] = val
#        生成过滤条件
        filter_expr = f"source == '{source_filter}'" if source_filter else ""
#         创建检向量检索请求
        dense_req = AnnSearchRequest(
            data=[dense_q],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr
        )

        sparse_req = AnnSearchRequest(
            data=[sparse_q],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=k,
            expr=filter_expr
        )
#       创建融合器，确定融合方案---先稠密后稀疏
        ranker = WeightedRanker(0.7,1.0)
#         开启混合检索
        results = self.client.hybrid_search(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]
#         对返回结果做处理
        chunks = [self.__doc_from_hit(hit["entity"]) for hit in results]
    #     给父块去重
        parents_doc = self.__get_unique_parent_docs(chunks)
    #     判断长度准备重排序!!!!!!!!!!!!!!!!query?
        pairs = [[query, doc.page_content] for doc in parents_doc]
    #    打分
        scores = self.reranker.predict(pairs)
        scored_docs = sorted(zip (scores,parents_doc),reverse=True)
        final_docs = [doc for doc in scored_docs]
        return final_docs[:conf.CANDIDATE_M]



    def __doc_from_hit(self, entity):
        """Milvus 结果转为 Document 对象"""
        return Document(
            page_content=entity.get("text"),
            metadata={
                "parent_id": entity.get("parent_id"),
                "parent_content": entity.get("parent_content"),
                "source": entity.get("source"),
                "timestamp": entity.get("timestamp")
            }
        )

    def __get_unique_parent_docs(self, chunks):
        """从子块中提取去重父块"""
        seen = set()
        unique_docs = []
        for chunk in chunks:
            content = chunk.metadata.get("parent_content")
            if content and content not in seen:
                seen.add(content)
                unique_docs.append(
                    Document(page_content=content, metadata=chunk.metadata)
                )
        return unique_docs


if __name__ == '__main__':
    # 单元测试：初始化向量存储，自动完成模型加载、集合创建、索引构建
    vs = VectorStore()
    # test_dir = r'G:\python\PythonProject\integrated_qa_system\rag_qa\data'
    # documents = process_documents(test_dir)
    # vs.add_documents(documents)

    # 查询
    docs = vs.hybrid_search_with_reranker(query="⼤语⾔模型 (LLM) 背景")
    for doc in docs:
        print(doc)
        print("--------------")