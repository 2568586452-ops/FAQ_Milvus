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
    """封装 jpkb 表（id, subject_name, question, answer）的查询操作，
    以及 conversations 会话记忆表（id, session_id, question, answer, timestamp）的读写操作。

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
    # ==================================会话记忆相关=================================
    # conversations 表结构：id(自增主键) / session_id / question / answer / timestamp
    # 每个会话仅保留最近 MAX_HISTORY_TURNS 轮对话，超出的旧记录在写入时裁剪
    MAX_HISTORY_TURNS = 5

    def fetch_recent_history(self, session_id: str) -> list:
        """获取最近 MAX_HISTORY_TURNS 轮对话历史，按时间正序返回。

        :param session_id: 会话ID
        :return: [{"question": ..., "answer": ...}, ...]
        """
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    SELECT question, answer
                    FROM conversations
                    WHERE session_id = %s
                    ORDER BY timestamp DESC, id DESC
                    LIMIT %s
                """, (session_id, self.MAX_HISTORY_TURNS))
                rows = cursor.fetchall()
            history = [{"question": row['question'], "answer": row['answer']} for row in rows]
            return history[::-1]  # 反转结果，按时间正序返回
        except pymysql.MySQLError as e:
            logger.error(f"获取对话历史失败: {e}")
            return []

    def update_session_history(self, session_id: str, question: str, answer: str) -> list:
        """保存一轮问答并裁剪，仅保留最近 MAX_HISTORY_TURNS 轮对话。

        :return: 更新后的最近对话历史（时间正序）
        """
        try:
            with self.connection.cursor() as cursor:
                # 1. 插入新对话
                cursor.execute("""
                    INSERT INTO conversations (session_id, question, answer, timestamp)
                    VALUES (%s, %s, %s, NOW())
                """, (session_id, question, answer))

                # 2. 删除超出最近 N 轮的旧记录
                #    MySQL 不允许 LIMIT 直接出现在 IN 子查询中，需再包一层派生表
                cursor.execute("""
                    DELETE FROM conversations
                    WHERE session_id = %s AND id NOT IN (
                        SELECT id FROM (
                            SELECT id
                            FROM conversations
                            WHERE session_id = %s
                            ORDER BY timestamp DESC, id DESC
                            LIMIT %s
                        ) AS keep
                    )
                """, (session_id, session_id, self.MAX_HISTORY_TURNS))
            self.connection.commit()
            return self.fetch_recent_history(session_id)
        except pymysql.MySQLError as e:
            logger.error(f"更新会话历史失败: {e}")
            self.connection.rollback()
            raise

    def clear_session_history(self, session_id: str) -> bool:
        """清除指定会话的全部历史记录。"""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    DELETE FROM conversations
                    WHERE session_id = %s
                """, (session_id,))
            self.connection.commit()
            logger.info(f"会话 {session_id} 历史已清除")
            return True
        except pymysql.MySQLError as e:
            logger.error(f"清除会话历史失败: {e}")
            self.connection.rollback()
            return False

    def clear_all_sessions_history(self) -> bool:
        """清除所有会话的全部历史记录。"""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("DELETE FROM conversations")
            self.connection.commit()
            logger.info("所有会话历史已清除")
            return True
        except pymysql.MySQLError as e:
            logger.error(f"清除所有会话历史失败: {e}")
            self.connection.rollback()
            return False

    def fetch_all_sessions(self) -> list:
        """获取所有会话列表（按最新时间排序）。

        :return: [{"session_id": ..., "count": ..., "last_time": "YYYY-MM-DD HH:MM:SS"}, ...]
        """
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    SELECT session_id, COUNT(*) AS turn_count, MAX(timestamp) AS last_time
                    FROM conversations
                    GROUP BY session_id
                    ORDER BY last_time DESC
                """)
                rows = cursor.fetchall()
            return [{
                "session_id": row['session_id'],
                "count": row['turn_count'],
                "last_time": row['last_time'].strftime("%Y-%m-%d %H:%M:%S") if row['last_time'] else ""
            } for row in rows]
        except pymysql.MySQLError as e:
            logger.error(f"获取会话列表失败: {e}")
            return []

    def get_session_count(self, session_id: str) -> int:
        """获取指定会话的对话总轮数。"""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    SELECT COUNT(*) AS cnt
                    FROM conversations
                    WHERE session_id = %s
                """, (session_id,))
                row = cursor.fetchone()
            return row['cnt']
        except pymysql.MySQLError as e:
            logger.error(f"获取会话总数失败: {e}")
            return 0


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
