"""
记忆系统单元测试：会话断点续传、摘要机制、HistoryStore SQL/降级、多用户隔离
"""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_interview_graph, compile_graph
from app.memory.history_store import HistoryStore
from app.memory.long_term import load_historical_weak_points, save_session_weak_points
from app.memory.session_store import InterviewSessionStore
from app.memory.summarizer import (
    build_context_text,
    should_summarize,
    update_conversation_summary,
)
from app.prompts.evaluate_prompt import EvaluateOutput, EvaluationResult


class _FakeCursor:
    def __init__(self, one=None, all_rows=None):
        self._one = one
        self._all = all_rows or []

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


class _FakeConn:
    def __init__(self, cursor=None):
        self.executed = []
        self.committed = False
        self._cursor = cursor or _FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        return self._cursor

    def commit(self):
        self.committed = True


class TestSummarizer(unittest.TestCase):
    def _messages(self, count):
        msgs = []
        for i in range(count):
            if i % 2 == 0:
                msgs.append(HumanMessage(content=f"候选人回答 {i}"))
            else:
                msgs.append(AIMessage(content=f"面试官提问 {i}"))
        return msgs

    def test_should_summarize_thresholds(self):
        self.assertFalse(should_summarize(self._messages(4)))
        self.assertTrue(should_summarize(self._messages(11)))
        long_msgs = [HumanMessage(content="长" * 2000), AIMessage(content="长" * 2500)]
        self.assertTrue(should_summarize(long_msgs))

    def test_summary_generated_when_threshold_exceeded(self):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = AIMessage(content="早期问答摘要：考察了 Redis 持久化，回答偏浅。")
        state = {"messages": self._messages(12), "conversation_summary": ""}

        summary = update_conversation_summary(state, llm=fake_llm)

        self.assertIn("Redis 持久化", summary)
        fake_llm.invoke.assert_called_once()
        _, kwargs = fake_llm.invoke.call_args
        self.assertEqual(kwargs.get("config"), {"tags": ["internal_summary"]})

    def test_summary_failure_degrades_safely(self):
        fake_llm = MagicMock()
        fake_llm.invoke.side_effect = RuntimeError("network error")
        state = {"messages": self._messages(12), "conversation_summary": "旧摘要"}

        summary = update_conversation_summary(state, llm=fake_llm)

        self.assertEqual(summary, "旧摘要")

    def test_no_summary_below_threshold(self):
        fake_llm = MagicMock()
        state = {"messages": self._messages(4), "conversation_summary": "已有摘要"}
        summary = update_conversation_summary(state, llm=fake_llm)
        self.assertEqual(summary, "已有摘要")
        fake_llm.invoke.assert_not_called()

    def test_build_context_prefers_summary_and_recent(self):
        msgs = self._messages(10)
        ctx = build_context_text(msgs, summary="早期摘要内容", recent_count=4)
        self.assertIn("早期摘要内容", ctx)
        self.assertIn("最近对话", ctx)
        self.assertIn("候选人回答 8", ctx)
        self.assertNotIn("候选人回答 0", ctx)

        fallback = build_context_text(msgs, summary="", recent_count=4)
        self.assertNotIn("早期摘要内容", fallback)
        self.assertIn("候选人回答 8", fallback)


class TestSessionStore(unittest.TestCase):
    def test_session_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = InterviewSessionStore(db_path=os.path.join(tmpdir, "sessions.db"))
            store.create_session("t-1", jd_summary="Python 后端", user_id="alice")
            store.create_session("t-2", jd_summary="Java 后端", user_id="bob")

            self.assertEqual(store.get("t-1")["status"], "in_progress")
            in_progress = store.list_in_progress(user_id="alice")
            self.assertEqual([s["thread_id"] for s in in_progress], ["t-1"])

            store.touch("t-1")
            store.update_status("t-1", "finished")
            self.assertEqual(store.get("t-1")["status"], "finished")
            self.assertEqual(store.list_in_progress(user_id="alice"), [])

            store.create_session("t-3", jd_summary="算法工程师", user_id="alice")
            store.update_status("t-3", "aborted")
            self.assertEqual(store.get("t-3")["status"], "aborted")


class TestSqliteResume(unittest.TestCase):
    @patch("app.nodes.review_node.save_session_weak_points")
    @patch("app.nodes.review_node.llm")
    @patch("app.nodes.evaluate_node.structured_evaluator")
    @patch("app.nodes.init_node.structured_llm")
    def test_resume_interrupted_interview_from_sqlite(
        self, mock_init_llm, mock_eval_llm, mock_review_llm, mock_save_wps
    ):
        """T07：SqliteSaver 中断后重新编译图，相同 thread_id 可恢复并继续到结束"""
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["请解释 Redis 持久化机制"],
            knowledge_points=["Redis 持久化"],
        )
        mock_review_llm.invoke.return_value = AIMessage(content="复盘内容")
        mock_eval_llm.invoke.side_effect = [
            EvaluationResult(
                is_correct=True,
                need_deep_probe=False,
                need_tool_call=False,
                feedback="回答正确",
            )
        ]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = os.path.join(tmpdir, "checkpoints.db")
            config = {"configurable": {"thread_id": "resume-thread-1"}}
            with patch("app.graph.CHECKPOINT_DB_PATH", db_path):
                app1 = compile_graph(build_interview_graph(), use_sqlite=True)
                try:
                    app1.invoke(
                        {
                            "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                            "jd": "Python 后端开发工程师",
                            "historical_weak_points": [],
                        },
                        config,
                    )
                    snap1 = app1.get_state(config)
                    self.assertEqual(snap1.values["current_stage"], "ask")
                    self.assertEqual(snap1.next, ("evaluate",))
                finally:
                    # 模拟进程退出：关闭连接
                    try:
                        app1.checkpointer.conn.close()
                    except Exception:
                        pass

                app2 = compile_graph(build_interview_graph(), use_sqlite=True)
                try:
                    snap2 = app2.get_state(config)
                    self.assertEqual(snap2.values["current_stage"], "ask")
                    self.assertEqual(snap2.values["interview_plan"], ["请解释 Redis 持久化机制"])
                    self.assertEqual(snap2.next, ("evaluate",))
                    self.assertTrue(any(isinstance(m, AIMessage) and "问题：" in m.content
                                        for m in snap2.values["messages"]))

                    # 使用恢复后的状态继续作答直至结束
                    app2.update_state(config, {"messages": [HumanMessage(content="RDB 和 AOF")]})
                    app2.invoke(None, config)
                    snap3 = app2.get_state(config)
                    self.assertEqual(snap3.next, ())
                    self.assertEqual(snap3.values["current_stage"], "review")
                    self.assertIn("面试复盘报告", snap3.values["messages"][-1].content)
                finally:
                    try:
                        app2.checkpointer.conn.close()
                    except Exception:
                        pass


class TestHistoryStoreSQL(unittest.TestCase):
    def test_init_alters_legacy_table_and_appends_with_user_id(self):
        fake_conn = _FakeConn(cursor=_FakeCursor(one=(7,)))
        with patch.dict(os.environ, {"POSTGRESQL_URL": "postgresql://test"}, clear=False), \
                patch("app.memory.history_store.psycopg.connect", return_value=fake_conn) as mock_connect:
            store = HistoryStore(user_id="alice")
            new_id = store.append({
                "date": "2026-12-23 10:00",
                "jd": "JD",
                "jd_summary": "JD 摘要",
                "messages": [("user", "hi")],
                "weak_points": ["Redis 持久化"],
                "user_id": "alice",
            })

        self.assertEqual(new_id, 7)
        mock_connect.assert_called_with("postgresql://test", connect_timeout=3)
        sql_statements = [sql for sql, _ in fake_conn.executed]
        self.assertTrue(any("CREATE TABLE IF NOT EXISTS interview_history" in s for s in sql_statements))
        self.assertTrue(any("ADD COLUMN IF NOT EXISTS user_id" in s for s in sql_statements))
        insert_sql, insert_params = fake_conn.executed[-1]
        self.assertIn("INSERT INTO interview_history", insert_sql)
        self.assertEqual(insert_params[-1], "alice")

    def test_load_all_and_recent_weak_points_filter_by_user(self):
        cursor = _FakeCursor(all_rows=[
            (1, "2026-12-23 10:00", "jd", "jd摘要", [], ["Redis", "MySQL"]),
        ])
        fake_conn = _FakeConn(cursor=cursor)
        with patch.dict(os.environ, {"POSTGRESQL_URL": "postgresql://test"}, clear=False), \
                patch("app.memory.history_store.psycopg.connect", return_value=fake_conn):
            store = HistoryStore(user_id="bob")
            records = store.load_all()

            cursor._all = [(["Redis", "MySQL", "Redis"],), (["GIL"],)]
            wps = store.get_recent_weak_points(limit_sessions=5)

        self.assertEqual(records[0]["user_id"], "bob")
        self.assertEqual(records[0]["jd_summary"], "jd摘要")
        self.assertEqual(wps, ["Redis", "MySQL", "GIL"])
        select_statements = [sql for sql, _ in fake_conn.executed if "SELECT" in sql]
        self.assertTrue(all("user_id = %s" in s for s in select_statements))

    def test_missing_postgres_url_raises(self):
        with patch.dict(os.environ, {"POSTGRESQL_URL": ""}, clear=False):
            with self.assertRaises(ValueError):
                HistoryStore()


class TestMultiUserLocalMemory(unittest.TestCase):
    def test_local_memory_isolated_by_user_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = os.path.join(tmpdir, "weak_points.json")
            save_session_weak_points(["Redis 持久化"], file_path=mem_file, user_id="alice")
            save_session_weak_points(["MySQL MVCC"], file_path=mem_file, user_id="bob")

            with patch.dict(os.environ, {"POSTGRESQL_URL": ""}, clear=False):
                alice = load_historical_weak_points(file_path=mem_file, user_id="alice")
                bob = load_historical_weak_points(file_path=mem_file, user_id="bob")

            self.assertEqual(alice, ["Redis 持久化"])
            self.assertEqual(bob, ["MySQL MVCC"])

    def test_legacy_list_format_is_treated_as_default_user(self):
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = os.path.join(tmpdir, "legacy.json")
            with open(mem_file, "w", encoding="utf-8") as f:
                json.dump(["Redis 持久化", "GIL"], f, ensure_ascii=False)
            with patch.dict(os.environ, {"POSTGRESQL_URL": ""}, clear=False):
                loaded = load_historical_weak_points(file_path=mem_file)
            self.assertEqual(loaded, ["Redis 持久化", "GIL"])


class TestLazyConfig(unittest.TestCase):
    def test_module_import_does_not_initialize_llm(self):
        """T13：导入 config 模块不得触发 LLM 初始化（离线可导入）"""
        import importlib
        import app.config as config_module

        with patch("langchain.chat_models.init_chat_model", side_effect=AssertionError("import 阶段不应初始化 LLM")):
            reloaded = importlib.reload(config_module)

        self.assertTrue(hasattr(reloaded, "get_llm"))
        self.assertTrue(hasattr(reloaded, "get_embedding_model"))
        self.assertTrue(hasattr(reloaded, "llm"))

    def test_get_llm_applies_retry_policy(self):
        """T13：get_llm 懒加载并附带失败重试策略"""
        import app.config as config_module

        sentinel = object()
        fake_model = MagicMock()
        fake_model.with_retry.return_value = sentinel
        original_raw = config_module._raw_llm_instance
        original = config_module._llm_instance
        try:
            config_module._raw_llm_instance = None
            config_module._llm_instance = None
            with patch("langchain.chat_models.init_chat_model", return_value=fake_model) as mock_init:
                model = config_module.get_llm()
            self.assertIs(model, sentinel)
            mock_init.assert_called_once_with(model=config_module.CHAT_MODEL)
            fake_model.with_retry.assert_called_once_with(stop_after_attempt=config_module.LLM_MAX_RETRIES)
        finally:
            config_module._raw_llm_instance = original_raw
            config_module._llm_instance = original

    def test_structured_llm_binds_on_raw_model_not_retry_wrapper(self):
        """回归测试：with_structured_output 必须绑定在原始模型上，避免 RunnableRetry 报 AttributeError"""
        import app.config as config_module

        # 模拟真实场景：with_retry 返回不具备 with_structured_output 的对象
        retry_wrapped_llm = object()
        retry_wrapped_structured = MagicMock()
        bound_structured = MagicMock()
        bound_structured.with_retry.return_value = retry_wrapped_structured

        fake_raw_model = MagicMock()
        fake_raw_model.with_retry.return_value = retry_wrapped_llm
        fake_raw_model.with_structured_output.return_value = bound_structured

        original_raw = config_module._raw_llm_instance
        original = config_module._llm_instance
        try:
            config_module._raw_llm_instance = None
            config_module._llm_instance = None
            with patch("langchain.chat_models.init_chat_model", return_value=fake_raw_model):
                # 先初始化带重试的 get_llm()
                self.assertIs(config_module.get_llm(), retry_wrapped_llm)
                # 再绑定 structured output，不应因 RunnableRetry 缺少 with_structured_output 而报错
                structured = config_module.llm.with_structured_output(EvaluateOutput)
                self.assertIs(structured._get_bound(), retry_wrapped_structured)

            fake_raw_model.with_structured_output.assert_called_once_with(EvaluateOutput)
            bound_structured.with_retry.assert_called_once_with(stop_after_attempt=config_module.LLM_MAX_RETRIES)
        finally:
            config_module._raw_llm_instance = original_raw
            config_module._llm_instance = original


if __name__ == "__main__":
    unittest.main()
