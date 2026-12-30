"""
文本预处理---解决用户提问大小写不一致无法完成匹配的问题
实现思路：
1.调用lower()实现提问小写转换
2.jieba将处理后的question进行分词
"""
import jieba
from base.logger import logger

def pre_process(question):
    try:
        question_lower = question.lower()
        return jieba.lcut(question_lower)
    except Exception as e:
        logger.error(f"用户提问转小写出错了{e}")


if __name__ == '__main__':
    print(pre_process("介绍一下Top Barry"))