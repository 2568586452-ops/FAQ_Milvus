# mysql_qa/db/mysql_client.py
"""MySQL 客户端：负责 subjects_kg 数据库中问题 / 答案的查询。"""
import os
import sys
from base.logger import logger

# 无论从哪个目录运行本文件，都把项目根目录加入 sys.path，
# 保证顶层包 base 可以被导入（与 base/config.py 中 BASE_DIR 的定位方式一致）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pymysql
from pymysql.cursors import DictCursor

from base.config import config


class SQLClient:
    """封装 jpkb 表（id, subject_name, question, answer）的查询操作。

    用法::

        client = SQLClient()              # 初始化连接
        questions = client.fetch_questions()   # 查询所有问题
        answers = client.fetch_answers(questions[0])  # 查询问题对应的答案
        client.close()
    """

    def __init__(self, cfg=config):
        # 初始化连接：从 config.ini 读取 MySQL 配置并建立连接
        # DictCursor 让结果以字典形式返回，便于按列名取值
        try:
            self.connection = pymysql.connect(
                host=cfg.MYSQL_HOST,
                user=cfg.MYSQL_USER,
                password=cfg.MYSQL_PASSWORD,
                database=cfg.MYSQL_DATABASE,
                charset='utf8mb4',
                cursorclass=DictCursor,
            )
            logger.info("MySQL连接成功...")
        except Exception as e:
            logger.error(e)

    def fetch_questions(self):
        """查询所有问题，返回问题字符串列表。"""
        with self.connection.cursor() as cursor:
            cursor.execute('SELECT question FROM jpkb')
            rows = cursor.fetchall()
        return [row['question'] for row in rows]

    def fetch_answers(self, question):
        """查询问题对应的答案，返回答案字符串列表。

        :param question: 问题文本（参数化查询，避免 SQL 注入）
        """
        with self.connection.cursor() as cursor:
            cursor.execute(
                'SELECT answer FROM jpkb WHERE question = %s',
                (question,),
            )
            rows = cursor.fetchall()
        return [row['answer'] for row in rows]

    def close(self):
        """关闭数据库连接。"""
        if self.connection:
            self.connection.close()

    # 支持 with 语法：with SQLClient() as client: ...
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == '__main__':
    with SQLClient() as client:
        questions = client.fetch_questions()
        print(f'共查询到 {len(questions)} 个问题')
        for q in questions[:5]:
            print('问题:', q)
            print('答案:', client.fetch_answers(q)[:1])
