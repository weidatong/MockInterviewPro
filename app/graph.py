"""
LangGraph 核心编排 (定义节点、边、条件路由、编译 Graph) 与 CLI 入口
"""
import os
import sqlite3
import uuid
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END

from app.config import CHECKPOINT_DB_PATH, DEFAULT_USER_ID
from app.logger import get_logger
from app.nodes.evaluate_node import evaluate_answer_node, route_after_evaluation
from app.nodes.hint_node import hint_node
from app.nodes.init_node import interview_init_node, ask_question_node
from app.nodes.probe_node import probe_node
from app.nodes.review_node import review_node
from app.state import InterviewState
from app.tools.code_executor import execute_python_code, extract_python_code
from app.tools.web_search import search_from_web

logger = get_logger(__name__)

_READY_MESSAGE = "你好，我准备好了，请开始面试。"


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
    workflow.add_node("hint", hint_node)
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
            "probe": "probe",      # 回答浅显 → 深度追问
            "hint": "hint",        # 回答不佳 → 提示与降维引导
            "tools": "tools",      # 需要调工具 → 执行工具
            "review": "review",    # 面试完成 → 复盘
        }
    )

    # probe / hint / tools 执行完回到 evaluate
    workflow.add_edge("probe", "evaluate")
    workflow.add_edge("hint", "evaluate")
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
        except Exception as e:
            logger.warning("SqliteSaver 初始化失败，降级为 InMemorySaver: %s", e)
    return InMemorySaver()


def compile_graph(workflow: StateGraph, use_sqlite: bool = True):
    """编译图，配置 checkpointer 和中断"""
    app = workflow.compile(
        checkpointer=_create_checkpointer(use_sqlite=use_sqlite),
        interrupt_after=["ask", "probe", "hint"],  # 在 ask / probe / hint 之后中断，等待用户输入
    )
    return app


# ===== CLI 输入辅助函数 =====

def read_multiline_input(prompt: str, input_func=input, end_marker: str = "END") -> str:
    """
    读取多行输入：输入单独一行 END 或空行结束。
    :param prompt: 首次输入时的提示文案
    :param input_func: 输入函数（默认内置 input，便于单元测试注入）
    :param end_marker: 结束标记
    :return: 合并后的多行文本
    """
    lines = []
    first = True
    while True:
        line = input_func(prompt if first else "")
        first = False
        stripped = (line or "").strip()
        if stripped == end_marker:
            break
        if stripped == "":
            break
        lines.append((line or "").rstrip())
    return "\n".join(lines).strip()


def read_text_file(file_path: str) -> str:
    """读取本地文本文件（txt/md/pdf），失败时抛出异常"""
    lower = file_path.lower()
    if lower.endswith(".pdf"):
        from langchain_community.document_loaders import PDFPlumberLoader

        docs = PDFPlumberLoader(file_path).load()
        return "\n".join(d.page_content for d in docs).strip()
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def resolve_input_text(raw: str) -> str:
    """
    若输入是本地存在的文件路径（单行），则读取文件内容；否则原样返回文本。
    """
    text = (raw or "").strip()
    if not text:
        return ""
    if "\n" not in text and len(text) < 500 and os.path.isfile(text):
        return read_text_file(text)
    return text


def prompt_for_jd(input_func=input) -> str:
    """CLI 获取 JD：支持多行粘贴、END/空行结束、或直接输入本地文件路径"""
    while True:
        raw = read_multiline_input(
            "请输入 JD（支持粘贴多行，输入 END 或单独空行结束；也可直接输入本地文件路径，如 data/jds/Python开发工程师.txt）：",
            input_func=input_func,
        )
        text = resolve_input_text(raw)
        if text:
            return text
        print("JD 不能为空，请重新输入。")


def prompt_for_resume(input_func=input) -> str:
    """CLI 获取可选简历：直接回车 / END 跳过，或输入本地文件路径"""
    raw = read_multiline_input(
        "请输入个人简历（可选，直接回车或输入 END 跳过；也可直接输入本地文件路径）：",
        input_func=input_func,
    )
    return resolve_input_text(raw)


def save_cli_history(state_values: dict, jd: str, user_id: str = DEFAULT_USER_ID) -> bool:
    """
    面试正常结束后，将完整会话写入 HistoryStore（未配置 PostgreSQL 或连接失败时静默降级）。
    :return: 是否成功写入
    """
    if not os.getenv("POSTGRESQL_URL"):
        return False

    try:
        from app.memory.history_store import HistoryStore

        msgs = []
        for msg in state_values.get("messages", []):
            if isinstance(msg, HumanMessage):
                content = msg.content or ""
                if content == _READY_MESSAGE:
                    continue
                msgs.append(("user", content))
            elif isinstance(msg, AIMessage):
                content = msg.content or ""
                if content:
                    msgs.append(("assistant", content))
            elif isinstance(msg, ToolMessage):
                continue

        if not msgs:
            return False

        jd_text = (jd or "").strip()
        jd_summary = jd_text[:30] + "..." if len(jd_text) > 30 else jd_text
        record = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "jd": jd_text,
            "jd_summary": jd_summary,
            "messages": msgs,
            "weak_points": state_values.get("weak_points", []),
            "user_id": user_id,
        }
        HistoryStore().append(record)
        return True
    except Exception as e:
        logger.warning("CLI 面试历史写入失败（已忽略，不影响结束）: %s", e)
        return False


def run_cli():
    """CLI 交互主循环"""
    workflow = build_interview_graph()
    app = compile_graph(workflow)

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    jd_input = prompt_for_jd()
    resume_input = prompt_for_resume()
    user_id = DEFAULT_USER_ID

    initial_state = {
        "messages": [HumanMessage(content=_READY_MESSAGE)],
        "jd": jd_input,
        "resume": resume_input,
        "user_id": user_id,
    }

    # 第一次调用：执行 init → ask，然后中断等待回答
    app.invoke(initial_state, config)

    while True:
        snapshot = app.get_state(config)

        if snapshot.next == ():
            print('\n面试结束!')
            saved = save_cli_history(snapshot.values, jd_input, user_id=user_id)
            if saved:
                print("面试记录已写入历史存储。")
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
