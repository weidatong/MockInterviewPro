"""
LangGraph 状态机流转、工具路由、追问上限与跨会话长期记忆单元测试
"""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_interview_graph, compile_graph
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


if __name__ == "__main__":
    unittest.main()
