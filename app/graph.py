"""
LangGraph 核心编排 (定义节点、边、条件路由、编译 Graph)
"""
from datetime import datetime
import os
import sqlite3
import uuid

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END

from app.config import CHECKPOINT_DB_PATH
from app.nodes.init_node import interview_init_node, ask_question_node
from app.nodes.evaluate_node import evaluate_answer_node, route_after_evaluation
from app.nodes.probe_node import probe_node
from app.nodes.review_node import review_node
from app.state import InterviewState
from app.tools.code_executor import execute_python_code, extract_python_code
from app.tools.web_search import search_from_web


def tool_execution_node(state: InterviewState):
    """
    工具执行节点：根据 tool_name 和 tool_input 调用相应工具，结果以 ToolMessage 返回
    """
    tool_name = state.get("tool_name", "")
    explicit_input = (state.get("tool_input") or "").strip()

    # 若未显式提取 tool_input，则从候选人最新回答中回退提取
    human_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    last_answer = human_msgs[-1].content if human_msgs else ""

    tool_map = {
        "execute_python_code": execute_python_code,
        "python": execute_python_code,
        "search_from_web": search_from_web,
        "search_web": search_from_web,
        "web_search": search_from_web,
    }

    tool_fn = tool_map.get(tool_name)
    now_str = datetime.now().strftime("%H:%M:%S")

    if not tool_fn:
        err_msg = f"未知工具: {tool_name}，请选择可用工具: execute_python_code, search_from_web"
        return {
            "messages": [ToolMessage(content=err_msg, name=tool_name or "unknown", tool_call_id=str(uuid.uuid4()))],
            "current_stage": "tools",
            "tool_called_this_turn": True,
            "tool_logs": [{"time": now_str, "stage": "tools", "action": f"工具未找到: {tool_name}", "detail": err_msg}],
        }

    # 针对代码执行工具自动剥离自然语言/Markdown 代码块
    if tool_fn is execute_python_code:
        tool_arg = extract_python_code(explicit_input or last_answer)
    else:
        tool_arg = explicit_input or last_answer[:300]

    try:
        result = tool_fn.invoke(tool_arg)
        result_str = str(result)
        if len(result_str) > 3000:
            result_str = result_str[:3000] + "\n...(truncated)"
        return {
            "messages": [ToolMessage(content=result_str, name=tool_name, tool_call_id=str(uuid.uuid4()))],
            "current_stage": "tools",
            "tool_called_this_turn": True,
            "tool_logs": [{
                "time": now_str,
                "stage": "tools",
                "action": f"执行工具成功: {tool_name}",
                "detail": f"输入: {tool_arg[:200]}\n输出: {result_str[:400]}",
            }],
        }
    except Exception as e:
        err_str = f"工具执行出错: {type(e).__name__}: {e}"
        return {
            "messages": [ToolMessage(content=err_str, name=tool_name, tool_call_id=str(uuid.uuid4()))],
            "current_stage": "tools",
            "tool_called_this_turn": True,
            "tool_logs": [{
                "time": now_str,
                "stage": "tools",
                "action": f"执行工具失败: {tool_name}",
                "detail": err_str,
            }],
        }


def build_interview_graph() -> StateGraph:
    """构建面试状态机图"""
    workflow = StateGraph(InterviewState)

    # 添加节点
    workflow.add_node("init", interview_init_node)
    workflow.add_node("ask", ask_question_node)
    workflow.add_node("evaluate", evaluate_answer_node)
    workflow.add_node("probe", probe_node)
    workflow.add_node("tools", tool_execution_node)
    workflow.add_node("review", review_node)

    # 设置入口
    workflow.set_entry_point("init")

    # 边：init → ask → evaluate
    workflow.add_edge("init", "ask")
    workflow.add_edge("ask", "evaluate")

    # 条件边：根据评估结果决定下一步
    workflow.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {
            "ask": "ask",          # 回答合格 → 下一题
            "probe": "probe",      # 需要深挖 → 追问
            "tools": "tools",      # 需要调工具 → 执行工具
            "review": "review",    # 面试完成 → 复盘
        }
    )

    # probe / tools 执行完回到 evaluate
    workflow.add_edge("probe", "evaluate")
    workflow.add_edge("tools", "evaluate")

    # review 完成后结束
    workflow.add_edge("review", END)

    return workflow


def _create_checkpointer(use_sqlite: bool = True):
    """创建 Checkpointer，优先使用 SqliteSaver 持久化短期对话状态，失败时降级为 InMemorySaver"""
    if use_sqlite:
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver

            db_dir = os.path.dirname(CHECKPOINT_DB_PATH)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
            conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
            return SqliteSaver(conn)
        except Exception:
            pass
    return InMemorySaver()


def compile_graph(workflow: StateGraph, use_sqlite: bool = True):
    """编译图，配置 checkpointer 和中断"""
    app = workflow.compile(
        checkpointer=_create_checkpointer(use_sqlite=use_sqlite),
        interrupt_after=["ask", "probe"],  # 在 ask 或 probe 之后中断，等待用户输入
    )
    return app


def run_cli():
    """CLI 交互主循环"""
    workflow = build_interview_graph()
    app = compile_graph(workflow)

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    jd_input = input('请输入JD：\n')
    initial_state = {
        "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
        "jd": jd_input
    }

    # 第一次调用：执行 init → ask，然后中断等待回答
    app.invoke(initial_state, config)

    while True:
        snapshot = app.get_state(config)

        if snapshot.next == ():
            print('\n面试结束!')
            break

        # 显示 AI 最后一条消息（问题或追问）
        messages = snapshot.values.get("messages", [])
        if messages:
            last_msg = messages[-1]
            print(f"\n{last_msg.content}")

        user_input = input('\n候选人回答 (输入 quit 退出): ')
        if user_input.lower() == "quit":
            break

        # 注入用户输入到 state 并恢复执行
        app.update_state(config, {"messages": [HumanMessage(content=user_input)]})
        app.invoke(None, config)


if __name__ == '__main__':
    run_cli()
