import os
from datetime import datetime
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader

# 自定义文本分割器
from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter, AliTextSplitter
from langchain_text_splitters import MarkdownTextSplitter
# 自定义OCR加载器（支持PDF/Word/PPT/图片）
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader

# 项目基础配置与日志
from base.config import config as conf
from base.logger import logger


# ====================== 文件加载器映射表 ======================
# 支持的文件类型与对应加载器，统一管理便于扩展
document_loaders = {
    ".txt": TextLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".png": OCRIMGLoader,
    ".md": UnstructuredMarkdownLoader
}


def load_documents_from_directory(directory_path):
    """
    从指定目录递归加载所有支持的文档文件
    自动识别文件类型、添加元数据、异常捕获、日志记录
    :param directory_path: 文档根目录路径（如 data，包含 ai_data、java_data 等子目录）
    :return: LangChain Document 列表
    """
    # 存储所有加载完成的文档
    documents = []
    # 获取支持的文件后缀集合
    supported_extensions = document_loaders.keys()

    # 遍历子目录（如 ai_data、java_data）os,listdir,返回这个路径下所有的文件夹
    for subject_dir in os.listdir(directory_path):
        #拼接文件夹完整路径data+ai/java
        subject_path = os.path.join(directory_path, subject_dir)

        # 只处理目录
        if not os.path.isdir(subject_path):
            continue

        # 从目录名提取学科来源（如 ai_data → ai，java_data → java）
        source_subject = subject_dir.replace("_data", "")
        logger.info(f"开始处理学科: {source_subject}")

        # 递归遍历学科目录下的所有文件,os.walk会一直遍历找到最底层，每次迭代返回一个三元组（当前路径，当前所有文件夹名称，当前所有文件名称 ）
        for dirpath, dirnames, filenames in os.walk(subject_path):
            for file in filenames:
                file_path = os.path.join(dirpath, file)
                file_ext = os.path.splitext(file_path)[1].lower()
                # 文件类型支持 → 执行加载
                if file_ext in supported_extensions:
                    try:
                        # 获取对应文件加载器
                        loader_cls = document_loaders[file_ext]

                        # TXT 需指定 UTF-8 编码
                        if file_ext == ".txt":
                            loader = loader_cls(file_path, encoding="utf-8")
                        else:
                            loader = loader_cls(file_path)

                        # 加载文档内容
                        loaded_docs = loader.load()
                        # print(f"文档内容加载后: {loaded_docs}")

                        # 为每个文档统一添加元数据（用于后续检索溯源）
                        for doc in loaded_docs:
                            doc.metadata["source"] = source_subject  # 学科来源
                            doc.metadata["file_path"] = file_path  # 文件路径
                            doc.metadata["timestamp"] = datetime.now().isoformat()  # 入库时间

                        # 合并到总文档列表
                        documents.extend(loaded_docs)
                        logger.info(f"成功加载文件: {file_path}")
                    except Exception as e:
                        logger.error(f"加载文件失败: {file_path} | 错误信息: {str(e)}")
                # 不支持的文件类型
                else:
                    logger.warning(f"跳过不支持的文件类型: {file_path}")

    logger.info(f"目录加载完成，总计加载文档片段: {len(documents)}")
    return documents

# 完成父子分块
def process_documents(directory_path, parent_chunk_size=conf.PARENT_CHUNK_SIZE,
                      child_chunk_size=conf.CHILD_CHUNK_SIZE,
                      chunk_overlap=conf.CHUNK_OVERLAP):
    """
    文档分层分割核心函数（父子块结构）
    流程：加载文档 → 父块分割 → 子块分割 → 元数据绑定
    :param directory_path: 文档目录
    :param parent_chunk_size: 父块大小
    :param child_chunk_size: 子块大小
    :param chunk_overlap: 切块重叠长度
    :return: 带完整元数据的子块列表（用于向量入库）
    """
    # 首先调用上面封装好的函数读取所有文档,拿到所有文档列表
    documents = load_documents_from_directory(directory_path)
    # 准备splitter,区分md和普通文件
    pa_text_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    pa_markdown_splitter = AliTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    ch_text_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)
    ch_markdown_splitter = AliTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)
    ch_chunks = []

    for i, doc in enumerate(documents):
        file_path = doc.metadata["file_path"]
        file_ext = os.path.splitext(file_path)[1].lower()
        is_markdown = (file_ext == ".md")
        pa_splitter = pa_markdown_splitter if is_markdown else pa_text_splitter
        ch_splitter = ch_markdown_splitter if is_markdown else ch_text_splitter

        # 第一步：切父块（split_documents 接收 Document 列表）
        parent_docs = pa_splitter.split_documents([doc])
        for j, pa_doc in enumerate(parent_docs):
            parent_id = f"doc_{i}parent{j}"
            pa_doc.metadata["id"] = parent_id

            # 第二步：在每个父块内切子块
            child_docs = ch_splitter.split_documents([pa_doc])
            for k, ch_doc in enumerate(child_docs):
                # 给子块添加元数据：所属父块id、父块内容、子块id
                ch_doc.metadata["parent_content"] = pa_doc.page_content
                ch_doc.metadata["parent_id"] = parent_id
                ch_doc.metadata["id"] = f"{parent_id}_{k}"
                ch_chunks.append(ch_doc)

        logger.info(f"文档 {file_path} 分块完成，累计子块 {len(ch_chunks)} 个")

    logger.info(f"父子分块完成，共生成子块 {len(ch_chunks)} 个")
    return ch_chunks



if __name__ == '__main__':
    # 测试：加载指定学科目录文档
    test_dir = r'G:\python\PythonProject\integrated_qa_system\rag_qa\data'
    # docs = load_documents_from_directory(test_dir)
    # logger.info(f"最终加载文档数量: {len(docs)}")
    chunks = process_documents(test_dir)
    logger.info(f"最终子块数量: {len(chunks)}")