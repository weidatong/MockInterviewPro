"""
LangGraph 状态机流转、工具路由、追问上限与跨会话长期记忆单元测试
"""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import (
    build_interview_graph,
    compile_graph,
    prompt_for_jd,
    prompt_for_resume,
    read_multiline_input,
    resolve_input_text,
    save_cli_history,
)
from app.memory.long_term import load_historical_weak_points, save_session_weak_points
from app.prompts.evaluate_prompt import EvaluateOutput, EvaluationResult


class TestLongTermMemory(unittest.TestCase):
    def test_save_and_load_local_weak_points(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = os.path.join(tmpdir, "weak_points.json")
            save_session_weak_points(["Redis 持久化", "MySQL MVCC"], file_path=mem_file)
            save_session_weak_points(["MySQL MVCC", "Python GIL"], file_path=mem_file)

            with patch.dict(os.environ, {"POSTGRESQL_URL": ""}, clear=False):
                loaded = load_historical_weak_points(file_path=mem_file)

            self.assertEqual(loaded, ["Redis 持久化", "MySQL MVCC", "Python GIL"])


class TestInterviewGraphFlow(unittest.TestCase):
    @patch("app.nodes.review_node.save_session_weak_points")
    @patch("app.nodes.review_node.llm")
    @patch("app.nodes.probe_node.rag_search")
    @patch("app.nodes.probe_node.llm")
    @patch("app.nodes.evaluate_node.structured_evaluator")
    @patch("app.nodes.init_node.structured_llm")
    def test_full_interview_with_tool_and_probe_cap(
        self,
        mock_init_llm,
        mock_eval_llm,
        mock_probe_llm,
        mock_rag_search,
        mock_review_llm,
        mock_save_wps,
    ):
        # 2 道题的面试计划
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["请写一个计算阶乘的 Python 函数", "请解释 Redis 持久化机制"],
            knowledge_points=["Python 算法", "Redis 持久化"],
        )
        mock_rag_search.invoke.return_value = "RDB 写时复制与 AOF 混合持久化"
        mock_probe_llm.invoke.return_value = AIMessage(content="你能详细说明 AOF 重写期间如何保证数据不丢失吗？")
        mock_review_llm.invoke.return_value = AIMessage(content="### 总体评价\n表现良好，需加强 Redis 持久化。")

        # 依次模拟 evaluate 节点的 5 次调用：
        # Q1 第1次评估：触发 execute_python_code 工具
        # Q1 工具返回后评估：判定通过 → 进入 Q2
        # Q2 第1次评估：答错 → 追问1
        # Q2 第2次评估：仍答错 → 追问2
        # Q2 第3次评估：仍答错，但已达 MAX_PROBE_PER_QUESTION=2 → 强制进入 review
        mock_eval_llm.invoke.side_effect = [
            EvaluationResult(
                is_correct=False,
                need_deep_probe=False,
                need_tool_call=True,
                tool_name="execute_python_code",
                tool_input="def fact(n): return 1 if n <= 1 else n * fact(n-1)\nprint(fact(5))",
                feedback="需要运行代码验证",
            ),
            EvaluationResult(
                is_correct=True,
                need_deep_probe=False,
                need_tool_call=False,
                tool_name="",
                tool_input="",
                feedback="代码运行输出 120，验证通过！",
            ),
            EvaluationResult(
                is_correct=False,
                need_deep_probe=True,
                need_tool_call=False,
                feedback="回答不够准确",
            ),
            EvaluationResult(
                is_correct=False,
                need_deep_probe=True,
                need_tool_call=False,
                feedback="仍缺少核心细节",
            ),
            EvaluationResult(
                is_correct=False,
                need_deep_probe=True,
                need_tool_call=False,
                feedback="还是没答到点上",
            ),
        ]

        workflow = build_interview_graph()
        app = compile_graph(workflow, use_sqlite=False)
        config = {"configurable": {"thread_id": "test-thread-1"}}

        # 1) 启动面试：init → ask(Q1) → 中断
        app.invoke(
            {
                "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                "jd": "Python 后端开发工程师",
                "historical_weak_points": ["Redis 持久化"],
            },
            config,
        )
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "ask")
        self.assertEqual(snap.values["current_question_index"], 0)

        # 2) 回答 Q1（带代码）：evaluate → tools → evaluate → ask(Q2) → 中断
        app.update_state(config, {"messages": [HumanMessage(content="```python\ndef fact(n): return 1 if n<=1 else n*fact(n-1)\nprint(fact(5))\n```")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_question_index"], 1)
        self.assertEqual(snap.values["current_stage"], "ask")
        self.assertFalse(snap.values["tool_called_this_turn"])
        # T02：Q1 首轮 is_correct=False 但 need_tool_call=True，工具验证通过后不得误记入 weak_points
        self.assertNotIn("Python 算法", snap.values["weak_points"])

        # 3) 回答 Q2 第1次：进入 probe 1
        app.update_state(config, {"messages": [HumanMessage(content="就是存到硬盘里")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "probe")
        self.assertEqual(snap.values["probe_count"], 1)
        self.assertIn("Redis 持久化", snap.values["weak_points"])

        # 4) 回答 Q2 第2次：进入 probe 2
        app.update_state(config, {"messages": [HumanMessage(content="不太清楚细节")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "probe")
        self.assertEqual(snap.values["probe_count"], 2)

        # 5) 回答 Q2 第3次：达到单题追问上限 → 自动进入 review 并结束
        app.update_state(config, {"messages": [HumanMessage(content="还是不太会")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.next, ())
        self.assertEqual(snap.values["current_stage"], "review")
        self.assertIn("面试复盘报告", snap.values["messages"][-1].content)
        self.assertNotIn("Python 算法", snap.values["weak_points"])
        mock_save_wps.assert_called_once()

    @patch("app.nodes.init_node.structured_llm")
    def test_init_node_with_resume_and_streaming(self, mock_init_llm):
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["请介绍你简历中的高并发缓存项目"],
            knowledge_points=["高并发架构"],
        )

        workflow = build_interview_graph()
        app = compile_graph(workflow, use_sqlite=False)
        config = {"configurable": {"thread_id": "test-thread-stream"}}

        visited_nodes = []
        for update in app.stream(
            {
                "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                "jd": "后端架构师",
                "resume": "主导过日均亿级请求的 Redis 缓存平台改造",
                "historical_weak_points": [],
            },
            config,
            stream_mode="updates",
        ):
            visited_nodes.extend(update.keys())

        self.assertIn("init", visited_nodes)
        self.assertIn("ask", visited_nodes)

        # 验证简历文本确实注入到了初始化 LLM Prompt 中
        call_args = mock_init_llm.invoke.call_args[0][0]
        self.assertIn("日均亿级请求的 Redis 缓存平台改造", call_args[1]["content"])

        snap = app.get_state(config)
        self.assertIn("个人简历", snap.values["messages"][1].content)

    @patch("app.nodes.review_node.save_session_weak_points")
    @patch("app.nodes.review_node.llm")
    @patch("app.nodes.probe_node.rag_search")
    @patch("app.nodes.probe_node.llm")
    @patch("app.nodes.evaluate_node.structured_evaluator")
    @patch("app.nodes.init_node.structured_llm")
    def test_evaluate_prompt_contains_probe_question(
        self,
        mock_init_llm,
        mock_eval_llm,
        mock_probe_llm,
        mock_rag_search,
        mock_review_llm,
        mock_save_wps,
    ):
        """T01：追问轮次评估 prompt 必须包含当前追问问题正文，而不仅是主问题"""
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["请解释 Redis 持久化机制"],
            knowledge_points=["Redis 持久化"],
        )
        mock_rag_search.invoke.return_value = "RDB 写时复制与 AOF 混合持久化"
        mock_probe_llm.invoke.return_value = AIMessage(content="你能解释 RDB 的写时复制过程吗？")
        mock_review_llm.invoke.return_value = AIMessage(content="复盘报告")
        mock_eval_llm.invoke.side_effect = [
            EvaluationResult(
                is_correct=False,
                need_deep_probe=True,
                need_tool_call=False,
                feedback="回答较浅",
            ),
            EvaluationResult(
                is_correct=True,
                need_deep_probe=False,
                need_tool_call=False,
                feedback="追问回答正确",
            ),
        ]

        workflow = build_interview_graph()
        app = compile_graph(workflow, use_sqlite=False)
        config = {"configurable": {"thread_id": "test-thread-t01"}}

        app.invoke(
            {
                "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                "jd": "Python 后端开发工程师",
                "historical_weak_points": [],
            },
            config,
        )
        # 回答主问题 → 进入 probe
        app.update_state(config, {"messages": [HumanMessage(content="RDB 是内存快照")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "probe")
        self.assertEqual(snap.values["active_question"], "你能解释 RDB 的写时复制过程吗？")

        # 回答追问 → 第二次 evaluate
        app.update_state(config, {"messages": [HumanMessage(content="fork 子进程并写时复制")]})
        app.invoke(None, config)

        self.assertGreaterEqual(mock_eval_llm.invoke.call_count, 2)
        second_call_messages = mock_eval_llm.invoke.call_args_list[1][0][0]
        prompt_text = second_call_messages[1]["content"]
        self.assertIn("你能解释 RDB 的写时复制过程吗？", prompt_text)
        self.assertIn("当前正在作答的问题", prompt_text)
        self.assertIn("请解释 Redis 持久化机制", prompt_text)

    @patch("app.nodes.review_node.save_session_weak_points")
    @patch("app.nodes.review_node.llm")
    @patch("app.nodes.hint_node.llm")
    @patch("app.nodes.evaluate_node.structured_evaluator")
    @patch("app.nodes.init_node.structured_llm")
    def test_evaluate_to_hint_to_review_flow(
        self,
        mock_init_llm,
        mock_eval_llm,
        mock_hint_llm,
        mock_review_llm,
        mock_save_wps,
    ):
        """T06：evaluate → hint → evaluate → review 完整流转"""
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["请解释 Redis 持久化机制"],
            knowledge_points=["Redis 持久化"],
        )
        mock_hint_llm.invoke.return_value = AIMessage(
            content="提示与引导：别着急，先想想 Redis 把数据落盘有哪些方式？RDB 快照与 AOF 日志分别是什么？"
        )
        mock_review_llm.invoke.return_value = AIMessage(content="复盘内容")
        mock_eval_llm.invoke.side_effect = [
            EvaluationResult(
                is_correct=False,
                need_deep_probe=False,
                need_hint=True,
                need_tool_call=False,
                feedback="回答偏离了方向",
            ),
            EvaluationResult(
                is_correct=True,
                need_deep_probe=False,
                need_hint=False,
                need_tool_call=False,
                feedback="引导后回答正确",
            ),
        ]

        workflow = build_interview_graph()
        app = compile_graph(workflow, use_sqlite=False)
        config = {"configurable": {"thread_id": "test-thread-t06"}}

        app.invoke(
            {
                "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                "jd": "Python 后端开发工程师",
                "historical_weak_points": [],
            },
            config,
        )
        # 回答不佳 → hint 节点
        app.update_state(config, {"messages": [HumanMessage(content="不知道，没了解过")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "hint")
        self.assertEqual(snap.values["probe_count"], 1)
        self.assertEqual(snap.values["route_decision"], "hint")
        self.assertIn("RDB", snap.values["active_question"])
        self.assertTrue(snap.values["messages"][-1].content.startswith("提示与引导："))
        mock_hint_llm.invoke.assert_called_once()

        # 回答引导问题 → 再次 evaluate → 通过 → review
        app.update_state(config, {"messages": [HumanMessage(content="有 RDB 快照和 AOF 日志两种方式")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.next, ())
        self.assertEqual(snap.values["current_stage"], "review")
        self.assertIn("面试复盘报告", snap.values["messages"][-1].content)

        # 第二次评估 prompt 应包含 hint 的引导问题正文
        second_prompt = mock_eval_llm.invoke.call_args_list[1][0][0][1]["content"]
        self.assertIn("RDB 快照与 AOF 日志分别是什么", second_prompt)

    @patch("app.nodes.probe_node.rag_search")
    @patch("app.nodes.probe_node.llm")
    @patch("app.nodes.evaluate_node.structured_evaluator")
    @patch("app.nodes.init_node.structured_llm")
    def test_custom_num_questions_and_max_probe(
        self,
        mock_init_llm,
        mock_eval_llm,
        mock_probe_llm,
        mock_rag_search,
    ):
        """T09：自定义 num_questions=3 与 max_probe_per_question=1 生效"""
        mock_init_llm.invoke.return_value = EvaluateOutput(
            interview_plan=["Q1 基础原理", "Q2 架构设计", "Q3 实战排查"],
            knowledge_points=["基础原理", "架构设计", "实战排查"],
        )
        mock_rag_search.invoke.return_value = "参考资料"
        mock_probe_llm.invoke.return_value = AIMessage(content="能再具体说说底层实现吗？")
        mock_eval_llm.invoke.side_effect = [
            EvaluationResult(is_correct=False, need_deep_probe=True, need_tool_call=False, feedback="偏浅"),
            EvaluationResult(is_correct=False, need_deep_probe=True, need_tool_call=False, feedback="仍偏浅"),
        ]

        workflow = build_interview_graph()
        app = compile_graph(workflow, use_sqlite=False)
        config = {"configurable": {"thread_id": "test-thread-t09"}}

        app.invoke(
            {
                "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
                "jd": "高级后端工程师",
                "historical_weak_points": [],
                "num_questions": 3,
                "difficulty": "高级",
                "interview_style": "压力面",
                "max_probe_per_question": 1,
            },
            config,
        )
        # 初始化 Prompt 应体现题数 / 难度 / 风格
        init_messages = mock_init_llm.invoke.call_args[0][0]
        init_prompt_text = init_messages[0]["content"] + init_messages[1]["content"]
        self.assertIn("3", init_prompt_text)
        self.assertIn("高级", init_prompt_text)
        self.assertIn("压力面", init_prompt_text)

        # 第 1 次回答 → probe（probe_count=1）
        app.update_state(config, {"messages": [HumanMessage(content="回答比较浅")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_stage"], "probe")
        self.assertEqual(snap.values["probe_count"], 1)

        # 第 2 次回答 → 已达 max_probe_per_question=1 → 推进到 Q2
        app.update_state(config, {"messages": [HumanMessage(content="还是不够深入")]})
        app.invoke(None, config)
        snap = app.get_state(config)
        self.assertEqual(snap.values["current_question_index"], 1)
        self.assertEqual(snap.values["current_stage"], "ask")
        self.assertEqual(snap.values["probe_count"], 0)
        self.assertEqual(mock_probe_llm.invoke.call_count, 1)


class TestCliHelpers(unittest.TestCase):
    """T05：CLI 多行输入与文件路径加载辅助函数测试"""

    def test_read_multiline_input_ends_with_marker(self):
        lines = iter(["第一行 JD", "第二行 JD", "END"])
        text = read_multiline_input("请输入JD：", input_func=lambda _p: next(lines))
        self.assertEqual(text, "第一行 JD\n第二行 JD")

    def test_read_multiline_input_ends_with_blank_line(self):
        lines = iter(["第一行 JD", "第二行 JD", ""])
        text = read_multiline_input("请输入JD：", input_func=lambda _p: next(lines))
        self.assertEqual(text, "第一行 JD\n第二行 JD")

    def test_resolve_input_text_loads_local_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "jd.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("岗位职责：\n负责后端开发")
            self.assertEqual(resolve_input_text(path), "岗位职责：\n负责后端开发")
            self.assertEqual(resolve_input_text("纯文本 JD"), "纯文本 JD")

    def test_read_text_file_loads_pdf_page_content(self):
        from langchain_core.documents import Document
        from app.graph import read_text_file

        fake_loader = MagicMock()
        fake_loader.load.return_value = [
            Document(page_content="第一页 JD 内容"),
            Document(page_content="第二页 JD 内容"),
        ]
        with patch("langchain_community.document_loaders.PDFPlumberLoader", return_value=fake_loader):
            content = read_text_file("dummy.pdf")
        self.assertEqual(content, "第一页 JD 内容\n第二页 JD 内容")

    def test_prompt_for_jd_accepts_file_path_and_resume_can_skip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "jd.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# Python 后端 JD")
            lines = iter([path, "END"])
            jd = prompt_for_jd(input_func=lambda _p: next(lines))
            self.assertEqual(jd, "# Python 后端 JD")
        self.assertEqual(prompt_for_resume(input_func=lambda _p: ""), "")

    def test_save_cli_history_degrades_without_postgres(self):
        with patch.dict(os.environ, {"POSTGRESQL_URL": ""}, clear=False):
            self.assertFalse(save_cli_history({"messages": []}, "jd"))

    def test_save_cli_history_writes_record_when_postgres_configured(self):
        messages = [
            HumanMessage(content="你好，我准备好了，请开始面试。"),
            AIMessage(content="问题：请解释 Redis 持久化机制"),
            HumanMessage(content="RDB 和 AOF"),
            AIMessage(content="## 面试复盘报告\n\n复盘内容"),
        ]
        mock_store = MagicMock()
        with patch.dict(os.environ, {"POSTGRESQL_URL": "postgresql://test"}, clear=False), \
                patch("app.memory.history_store.HistoryStore", return_value=mock_store) as mock_cls:
            ok = save_cli_history(
                {"messages": messages, "weak_points": ["Redis 持久化"]},
                "Python 后端开发工程师",
                user_id="alice",
            )

        self.assertTrue(ok)
        mock_cls.assert_called_once()
        record = mock_store.append.call_args[0][0]
        self.assertEqual(record["user_id"], "alice")
        self.assertEqual(record["weak_points"], ["Redis 持久化"])
        self.assertTrue(all(role in ("user", "assistant") for role, _ in record["messages"]))


if __name__ == "__main__":
    unittest.main()
