# tests/test_mysql_client.py
"""SQLClient 单元测试（mock 连接）+ 集成测试（真实数据库，不可用时自动跳过）。"""
import os
import sys
import unittest
from datetime import datetime
from unittest import mock

# 确保可以从项目根目录导入 base / mysql_qa 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymysql
from pymysql.cursors import DictCursor

from base.config import config
from mysql_qa.db.mysql_client import SQLClient


def make_fake_cursor(rows):
    """构造一个支持 with 语法的假游标，fetchall 返回 rows。"""
    fake_cursor = mock.MagicMock()
    fake_cursor.fetchall.return_value = rows
    # with self.connection.cursor() as cursor: 需要 __enter__/__exit__
    fake_cursor.__enter__.return_value = fake_cursor
    fake_cursor.__exit__.return_value = False
    return fake_cursor


class TestSQLClientUnit(unittest.TestCase):
    """单元测试：mock 掉 pymysql.connect，不依赖真实数据库。"""

    def setUp(self):
        patcher = mock.patch('mysql_qa.db.mysql_client.pymysql.connect')
        self.mock_connect = patcher.start()
        self.addCleanup(patcher.stop)
        # pymysql.connect 返回的假连接，其 cursor() 返回假游标
        self.mock_connection = self.mock_connect.return_value
        self.client = SQLClient()

    def test_init_uses_config_values(self):
        """初始化连接时应使用 config.ini 中的配置。"""
        self.mock_connect.assert_called_once_with(
            host=config.MYSQL_HOST,
            user=config.MYSQL_USER,
            password=config.MYSQL_PASSWORD,
            database=config.MYSQL_DATABASE,
            charset='utf8mb4',
            cursorclass=DictCursor,
        )

    def test_fetch_questions(self):
        """查询所有问题应返回问题字符串列表。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([
            {'question': '什么是 Python?'},
            {'question': '什么是 Java?'},
        ])
        result = self.client.fetch_questions()
        self.assertEqual(result, ['什么是 Python?', '什么是 Java?'])
        # 验证执行的 SQL
        self.mock_connection.cursor.return_value.execute.assert_called_once_with(
            'SELECT question FROM jpkb'
        )

    def test_fetch_questions_empty(self):
        """表为空时返回空列表。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([])
        self.assertEqual(self.client.fetch_questions(), [])

    def test_fetch_answers(self):
        """查询问题对应的答案应返回答案字符串列表。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([
            {'answer': 'Python 是一种解释型语言。'},
            {'answer': 'Python 由 Guido 发明。'},
        ])
        result = self.client.fetch_answers('什么是 Python?')
        self.assertEqual(
            result,
            ['Python 是一种解释型语言。', 'Python 由 Guido 发明。'],
        )

    def test_fetch_answers_uses_parameterized_query(self):
        """答案查询必须使用参数化 SQL（%s 占位 + 参数元组），防止 SQL 注入。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([])
        self.client.fetch_answers("1' OR '1'='1")
        self.mock_connection.cursor.return_value.execute.assert_called_once_with(
            'SELECT answer FROM jpkb WHERE question = %s',
            ("1' OR '1'='1",),
        )

    def test_fetch_answers_empty(self):
        """问题不存在时返回空列表。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([])
        self.assertEqual(self.client.fetch_answers('不存在的问题'), [])

    def test_close(self):
        """close 应关闭底层连接。"""
        self.client.close()
        self.mock_connection.close.assert_called_once()

    def test_context_manager(self):
        """支持 with 语法，退出时自动关闭连接。"""
        with SQLClient() as client:
            self.assertIsNotNone(client.connection)
        self.mock_connection.close.assert_called_once()


class TestSessionMemoryUnit(unittest.TestCase):
    """单元测试：conversations 会话记忆表相关方法（mock 掉 MySQL）。"""

    def setUp(self):
        patcher = mock.patch('mysql_qa.db.mysql_client.pymysql.connect')
        self.mock_connect = patcher.start()
        self.addCleanup(patcher.stop)
        self.mock_connection = self.mock_connect.return_value
        self.client = SQLClient()

    def test_fetch_recent_history_returns_chronological_order(self):
        """历史应返回时间正序（SQL 倒序取最近 N 条后反转）。"""
        rows = [
            {'question': 'Q3', 'answer': 'A3'},
            {'question': 'Q2', 'answer': 'A2'},
        ]
        self.mock_connection.cursor.return_value = make_fake_cursor(rows)
        history = self.client.fetch_recent_history('s1')
        self.assertEqual(
            history,
            [{'question': 'Q2', 'answer': 'A2'}, {'question': 'Q3', 'answer': 'A3'}],
        )

    def test_update_session_history_inserts_then_trims(self):
        """更新历史应依次：INSERT 新对话 → DELETE 超出5轮的旧记录 → commit。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([])
        self.client.update_session_history('s1', 'Q', 'A')
        calls = self.mock_connection.cursor.return_value.execute.call_args_list
        self.assertEqual(len(calls), 3)  # INSERT + DELETE + SELECT（内部读回历史）
        self.assertIn('INSERT INTO conversations', calls[0].args[0])
        self.assertEqual(calls[0].args[1], ('s1', 'Q', 'A'))
        self.assertIn('DELETE FROM conversations', calls[1].args[0])
        self.assertEqual(calls[1].args[1], ('s1', 's1', 5))
        self.mock_connection.commit.assert_called_once()

    def test_clear_session_history(self):
        """清除指定会话历史应执行参数化 DELETE 并 commit。"""
        self.mock_connection.cursor.return_value = make_fake_cursor([])
        self.assertTrue(self.client.clear_session_history('s1'))
        execute = self.mock_connection.cursor.return_value.execute
        self.assertIn('DELETE FROM conversations', execute.call_args.args[0])
        self.assertEqual(execute.call_args.args[1], ('s1',))
        self.mock_connection.commit.assert_called_once()

    def test_get_session_count(self):
        """会话轮数应按 DictCursor 的列名取值。"""
        fake_cursor = make_fake_cursor([])
        fake_cursor.fetchone.return_value = {'cnt': 7}
        self.mock_connection.cursor.return_value = fake_cursor
        self.assertEqual(self.client.get_session_count('s1'), 7)

    def test_fetch_all_sessions_formats_datetime(self):
        """会话列表应含 session_id / 轮数 / 格式化后的最新时间。"""
        rows = [{'session_id': 's1', 'turn_count': 2,
                 'last_time': datetime(2026, 1, 1, 10, 30, 0)}]
        self.mock_connection.cursor.return_value = make_fake_cursor(rows)
        sessions = self.client.fetch_all_sessions()
        self.assertEqual(sessions, [{
            'session_id': 's1', 'count': 2, 'last_time': '2026-01-01 10:30:00',
        }])


def _db_reachable():
    """探测本地 MySQL 是否可用；可用返回 (True, None)，否则 (False, 原因)。"""
    try:
        conn = pymysql.connect(
            host=config.MYSQL_HOST,
            user=config.MYSQL_USER,
            password=config.MYSQL_PASSWORD,
            database=config.MYSQL_DATABASE,
            connect_timeout=3,
        )
        conn.close()
        return True, None
    except Exception as exc:  # 连接失败 / 密码错误 / 库不存在等
        return False, f'{type(exc).__name__}: {exc}'


_DB_OK, _DB_REASON = _db_reachable()  # 模块加载时探测一次，避免重复连接


@unittest.skipUnless(_DB_OK, f'跳过：本地 MySQL 不可用（{_DB_REASON}）')
class TestSQLClientIntegration(unittest.TestCase):
    """集成测试：连接真实数据库 subjects_kg 验证查询结果。

    前提：已导入 sql/subjects_kg.sql，且 config.ini 中 MySQL 配置正确。
    """

    @classmethod
    def setUpClass(cls):
        cls.client = SQLClient()
        cls.questions = cls.client.fetch_questions()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_fetch_questions_non_empty(self):
        """jpkb 表应能查到问题，且均为非空字符串。"""
        self.assertGreater(len(self.questions), 0)
        for q in self.questions:
            self.assertIsInstance(q, str)
            self.assertNotEqual(q.strip(), '')

    def test_each_question_has_answer(self):
        """每个问题都应能查到至少一个非空答案。"""
        for q in self.questions[:20]:  # 抽样验证，避免全表扫描拖慢测试
            answers = self.client.fetch_answers(q)
            self.assertGreater(len(answers), 0, f'问题「{q[:30]}…」没有答案')
            self.assertTrue(all(a and isinstance(a, str) for a in answers))

    def test_unknown_question_returns_empty(self):
        """查询不存在的问题应返回空列表。"""
        result = self.client.fetch_answers('这是一个绝对不存在的问题xyz123')
        self.assertEqual(result, [])

    def test_answers_count_matches_table(self):
        """问题总数应与表中记录数一致（当前数据中问题唯一）。"""
        with self.client.connection.cursor() as cursor:
            cursor.execute('SELECT COUNT(*) AS cnt FROM jpkb')
            total = cursor.fetchone()['cnt']
        self.assertEqual(len(self.questions), total)


if __name__ == '__main__':
    unittest.main(verbosity=2)
