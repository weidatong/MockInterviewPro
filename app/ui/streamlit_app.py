"""
Streamlit 主程序 (聊天界面、文件上传、断点续传、复盘导出)

启动方式：
    streamlit run app/ui/streamlit_app.py
"""
import os
import sys
import uuid
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage

from app.config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_INTERVIEW_STYLE,
    DEFAULT_MAX_PROBE_PER_QUESTION,
    DEFAULT_NUM_QUESTIONS,
    DEFAULT_USER_ID,
)
from app.graph import build_interview_graph, compile_graph
from app.logger import get_logger
from app.memory.history_store import HistoryStore
from app.memory.session_store import InterviewSessionStore
from app.ui.components import (
    render_chat_message,
    render_file_uploader,
    render_history_panel,
    render_sidebar,
)
from app.ui.report_export import build_report_filename, build_report_markdown

logger = get_logger(__name__)

_DIFFICULTY_OPTIONS = ["初级", "中级", "高级"]
_STYLE_OPTIONS = ["标准", "压力面", "友好引导"]


def init_session():
    """初始化 session state"""
    if "graph" not in st.session_state:
        # PostgreSQL history store
        try:
            st.session_state.history_store = HistoryStore(user_id=DEFAULT_USER_ID)
            st.session_state.history_store_ok = True
        except Exception as e:
            st.session_state.history_store = None
            st.session_state.history_store_ok = False
            logger.warning("PostgreSQL 存储初始化失败: %s", e)

        # SQLite 会话元数据（断点续传）
        try:
            st.session_state.session_store = InterviewSessionStore()
        except Exception as e:
            st.session_state.session_store = None
            logger.warning("会话元数据存储初始化失败: %s", e)

        workflow = build_interview_graph()
        app = compile_graph(workflow)
        st.session_state.graph = app
        st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        st.session_state.interview_started = False
        st.session_state.interview_finished = False
        st.session_state.jd_text = ""
        st.session_state.resume_text = ""
        st.session_state.cached_messages = []
        st.session_state.awaiting_input = False
        st.session_state.interview_history = _load_history_from_db()
        st.session_state.viewing_history_index = -1
        st.session_state.history_jd = ""
        st.session_state.processing = False
        st.session_state.pending_input = None
        st.session_state.last_error = ""
        st.session_state.failed_input = None
        st.session_state.user_id = DEFAULT_USER_ID
        # 面试参数默认值
        st.session_state.num_questions = DEFAULT_NUM_QUESTIONS
        st.session_state.difficulty = DEFAULT_DIFFICULTY
        st.session_state.interview_style = DEFAULT_INTERVIEW_STYLE
        st.session_state.max_probe_per_question = DEFAULT_MAX_PROBE_PER_QUESTION


_NODE_LABELS = {
    "init": "正在解析 JD / 简历并生成面试计划...",
    "ask": "正在组织面试问题...",
    "evaluate": "正在评估你的回答...",
    "tools": "正在调用外部工具验证...",
    "probe": "正在检索知识库并生成深度追问...",
    "hint": "正在生成提示与降维引导...",
    "review": "正在生成面试复盘报告...",
}

# 仅对面向用户的最终回复节点做 token 级流式渲染，避免 evaluate 的结构化 JSON 污染聊天区
_USER_FACING_STREAM_NODES = {"probe", "hint", "review"}


def _chunk_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


def _stream_graph_with_status(graph, payload, config, status_title: str):
    """
    流式执行图：
    - 优先使用 stream_mode=["updates", "messages"]，对 probe/hint/review 的 AIMessageChunk 做打字机渲染；
    - 若当前 LangGraph 版本兼容性导致双模式流式异常（且尚未产生事件），兜底回退为 stream_mode="updates"。
    """
    started = False

    def _run_updates_only():
        with st.status(status_title, expanded=True) as status:
            for update in graph.stream(payload, config, stream_mode="updates"):
                if isinstance(update, dict):
                    for node_name in update.keys():
                        if node_name in _NODE_LABELS:
                            st.write(_NODE_LABELS[node_name])
            status.update(label="处理完成", state="complete", expanded=False)

    try:
        events = graph.stream(payload, config, stream_mode=["updates", "messages"])
        with st.status(status_title, expanded=True) as status:
            streamed_buffers = {}
            placeholders = {}
            for event in events:
                if not (isinstance(event, tuple) and len(event) == 2):
                    continue
                mode, data = event
                if mode == "updates":
                    started = True
                    if isinstance(data, dict):
                        for node_name in data.keys():
                            if node_name in _NODE_LABELS:
                                st.write(_NODE_LABELS[node_name])
                elif mode == "messages":
                    started = True
                    try:
                        chunk, metadata = data
                    except Exception:
                        continue
                    node_name = (metadata or {}).get("langgraph_node")
                    tags = (metadata or {}).get("tags") or []
                    if node_name not in _USER_FACING_STREAM_NODES or "internal_summary" in tags:
                        continue
                    text = _chunk_text(chunk)
                    if not text:
                        continue
                    buf = streamed_buffers.get(node_name, "") + text
                    streamed_buffers[node_name] = buf
                    if node_name not in placeholders:
                        st.caption(f"实时输出（{node_name}）：")
                        placeholders[node_name] = st.empty()
                    placeholders[node_name].markdown(buf)
            status.update(label="处理完成", state="complete", expanded=False)
    except Exception as e:
        if started:
            raise
        logger.warning("双模式流式输出不可用，降级为 updates 模式: %s", e)
        _run_updates_only()


# ===== 会话元数据辅助 =====

def _get_session_store():
    return st.session_state.get("session_store")


def _session_create(thread_id: str, jd: str, user_id: str = "default"):
    store = _get_session_store()
    if not store:
        return
    try:
        jd_text = (jd or "").strip()
        jd_summary = jd_text[:30] + "..." if len(jd_text) > 30 else jd_text
        store.create_session(thread_id, jd_summary=jd_summary, user_id=user_id)
    except Exception as e:
        logger.warning("记录会话元数据失败: %s", e)


def _session_touch(status=None):
    store = _get_session_store()
    if not store:
        return
    try:
        thread_id = st.session_state.config["configurable"]["thread_id"]
        store.touch(thread_id, status=status)
    except Exception as e:
        logger.warning("更新会话元数据失败: %s", e)


def _load_unfinished_sessions() -> list:
    store = _get_session_store()
    if not store:
        return []
    try:
        return store.list_in_progress(
            limit=5, user_id=st.session_state.get("user_id", DEFAULT_USER_ID)
        )
    except Exception as e:
        logger.warning("加载未完成会话失败: %s", e)
        return []


def _current_state_values() -> dict:
    if not st.session_state.get("interview_started"):
        return {}
    try:
        snap = st.session_state.graph.get_state(st.session_state.config)
        return snap.values if hasattr(snap, "values") else {}
    except Exception:
        return {}


def do_start_interview():
    """执行面试启动（流式执行图），结果写入 session_state"""
    graph = st.session_state.graph
    config = st.session_state.config
    jd = st.session_state.jd_text
    resume = st.session_state.get("resume_text", "")
    user_id = st.session_state.get("user_id", DEFAULT_USER_ID)

    initial_state = {
        "messages": [HumanMessage(content="你好，我准备好了，请开始面试。")],
        "jd": jd,
        "resume": resume,
        "num_questions": int(st.session_state.get("num_questions", DEFAULT_NUM_QUESTIONS)),
        "difficulty": st.session_state.get("difficulty", DEFAULT_DIFFICULTY),
        "interview_style": st.session_state.get("interview_style", DEFAULT_INTERVIEW_STYLE),
        "max_probe_per_question": int(
            st.session_state.get("max_probe_per_question", DEFAULT_MAX_PROBE_PER_QUESTION)
        ),
        "user_id": user_id,
    }

    _stream_graph_with_status(graph, initial_state, config, "正在分析 JD 并准备首轮提问...")
    st.session_state.interview_started = True
    st.session_state.history_jd = jd
    st.session_state.last_error = ""
    _session_create(config["configurable"]["thread_id"], jd, user_id=user_id)

    snapshot = graph.get_state(config)
    _cache_messages(snapshot)


def _already_injected_user_input(graph, config, user_input: str) -> bool:
    """检查当前图状态末尾是否已包含本次用户输入（用于异常重试时避免重复注入）"""
    try:
        snapshot = graph.get_state(config)
        values = snapshot.values if hasattr(snapshot, "values") else {}
        msgs = values.get("messages", []) if isinstance(values, dict) else []
        if msgs and isinstance(msgs[-1], HumanMessage) and (msgs[-1].content or "") == user_input:
            return True
    except Exception:
        pass
    return False


def do_resume_interview(user_input: str):
    """恢复面试执行（流式展示评估、工具调用与追问进度）"""
    graph = st.session_state.graph
    config = st.session_state.config

    if not _already_injected_user_input(graph, config, user_input):
        graph.update_state(config, {"messages": [HumanMessage(content=user_input)]})

    _stream_graph_with_status(graph, None, config, "面试官正在评估回答...")

    snapshot = graph.get_state(config)
    _cache_messages(snapshot)

    if hasattr(snapshot, 'next') and snapshot.next == ():
        st.session_state.interview_finished = True
        st.session_state.awaiting_input = False
        _save_to_history()
        _session_touch(status="finished")
    else:
        st.session_state.awaiting_input = True
        _session_touch()


def reset_interview_state():
    """仅重置面试会话相关状态，保留 graph / history_store / session_store 实例"""
    st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    st.session_state.interview_started = False
    st.session_state.interview_finished = False
    st.session_state.awaiting_input = False
    st.session_state.cached_messages = []
    st.session_state.jd_text = ""
    st.session_state.resume_text = ""
    st.session_state.pop("jd_input_area", None)
    st.session_state.pop("resume_input_area", None)
    st.session_state.pop("last_jd_file_id", None)
    st.session_state.pop("last_resume_file_id", None)
    st.session_state.history_jd = ""
    st.session_state.processing = False
    st.session_state.pending_input = None
    st.session_state.last_error = ""
    st.session_state.failed_input = None
    st.session_state.viewing_history_index = -1


def do_quit_interview():
    """
    退出当前面试，保存历史记录，回到欢迎界面
    """
    if st.session_state.interview_started and not st.session_state.interview_finished:
        st.session_state.interview_finished = True
        st.session_state.awaiting_input = False
        _save_to_history()
        _session_touch(status="aborted")

    reset_interview_state()


def do_load_session(thread_id: str) -> bool:
    """从 SqliteSaver checkpoint 恢复指定 thread_id 的未完成面试"""
    graph = st.session_state.graph
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = graph.get_state(config)
    except Exception as e:
        st.warning(f"读取会话状态失败: {e}")
        return False

    values = snapshot.values if hasattr(snapshot, "values") else {}
    if not values or not values.get("messages"):
        st.warning("该会话状态已失效，无法恢复。")
        return False

    st.session_state.config = config
    _cache_messages(snapshot)
    st.session_state.interview_started = True
    st.session_state.history_jd = values.get("jd", "")
    st.session_state.jd_text = values.get("jd", "")
    st.session_state.resume_text = values.get("resume", "")
    finished = hasattr(snapshot, "next") and snapshot.next == ()
    st.session_state.interview_finished = finished
    st.session_state.awaiting_input = not finished
    st.session_state.viewing_history_index = -1
    st.session_state.processing = False
    st.session_state.pending_input = None
    st.session_state.last_error = ""
    st.session_state.failed_input = None
    if finished:
        _session_touch(status="finished")
    return True


def _load_history_from_db() -> list:
    """从 PostgreSQL 加载历史记录"""
    store = st.session_state.get("history_store")
    if store:
        try:
            return store.load_all()
        except Exception as e:
            logger.warning("从 PostgreSQL 加载历史记录失败: %s", e)
    return []


def _save_history_to_db(record: dict):
    """将一条历史记录存入 PostgreSQL"""
    store = st.session_state.get("history_store")
    if not store:
        return
    try:
        new_id = store.append(record)
        record["id"] = new_id
    except Exception as e:
        logger.warning("保存历史记录到 PostgreSQL 失败: %s", e)


def _save_to_history():
    """
    将当前面试保存到历史记录（PostgreSQL + session_state）
    """
    msgs = st.session_state.cached_messages
    if not msgs:
        return

    # 避免重复保存（已经保存过的就不再保存）
    jd = st.session_state.history_jd
    for record in st.session_state.interview_history:
        if record.get("jd") == jd and record.get("messages") == msgs:
            return

    # 提取 JD 摘要（取前 30 字）
    jd_summary = jd.strip()[:30] + "..." if len(jd.strip()) > 30 else jd.strip()

    # 从图状态获取薄弱点
    weak_points = []
    try:
        snap = st.session_state.graph.get_state(st.session_state.config)
        state_values = snap.values if hasattr(snap, 'values') else {}
        weak_points = state_values.get("weak_points", [])
    except Exception:
        weak_points = []

    record = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "jd": jd,
        "jd_summary": jd_summary,
        "messages": msgs.copy(),
        "weak_points": weak_points,
        "user_id": st.session_state.get("user_id", DEFAULT_USER_ID),
    }

    # 先写入 DB（获取自增 id），再追加到 session_state
    _save_history_to_db(record)  # 在 record 中设置 id
    if "id" not in record:
        record["id"] = len(st.session_state.interview_history) + 1
    st.session_state.interview_history.append(record)


def _cache_messages(snapshot):
    """从 snapshot 提取消息并缓存到 session_state"""
    values = snapshot.values if hasattr(snapshot, 'values') else {}
    msgs = values.get("messages", []) if isinstance(values, dict) else []
    result = []
    for msg in msgs:
        if isinstance(msg, ToolMessage):
            # 工具原始返回展示在侧边栏 Agent 日志中，不污染主聊天气泡
            continue
        if isinstance(msg, HumanMessage):
            content = msg.content or ""
            if content == "你好，我准备好了，请开始面试。":
                continue
            result.append(("user", content))
        else:
            content = msg.content or ""
            if content:
                result.append(("assistant", content))
    st.session_state.cached_messages = result


def _render_report_download(messages, jd="", weak_points=None, date="", key="download_report"):
    report_md = build_report_markdown(
        messages, jd=jd, weak_points=weak_points, date=date
    )
    st.download_button(
        "下载复盘报告 (.md)",
        data=report_md,
        file_name=build_report_filename(),
        mime="text/markdown",
        key=key,
    )


def render_history_view():
    """
    在主区域渲染选中的历史对话
    """
    idx = st.session_state.get("viewing_history_index", -1)
    history = st.session_state.get("interview_history", [])
    if idx < 0 or idx >= len(history):
        return False

    record = history[idx]
    st.markdown("---")
    st.markdown(f"## 历史对话 #{record['id']}")
    st.caption(f"时间: {record['date']}  |  JD: {record['jd_summary']}")

    if record.get("weak_points"):
        with st.expander("薄弱知识点"):
            for wp in record["weak_points"]:
                st.warning(f"• {wp}")

    for role, content in record["messages"]:
        render_chat_message(role, content)

    _render_report_download(
        record.get("messages", []),
        jd=record.get("jd", ""),
        weak_points=record.get("weak_points"),
        date=record.get("date", ""),
        key=f"download_history_report_{record.get('id', idx)}",
    )

    if st.button("关闭历史对话"):
        st.session_state.viewing_history_index = -1
        st.rerun()

    return True


# ==== 页面主体 ====
st.set_page_config(page_title="MockInterview Pro", layout="wide")
st.title("MockInterview Pro - 智能模拟面试官")

init_session()

# ===== 侧边栏 =====
with st.sidebar:
    # 退出面试按钮（只在面试进行中显示）
    if st.session_state.interview_started and not st.session_state.interview_finished:
        if st.button("退出面试", type="secondary", use_container_width=True):
            do_quit_interview()
            st.rerun()

    render_sidebar(_current_state_values())

    # 历史面试记录（仅列表，详情统一在主区域展示）
    render_history_panel()

# ===== 主聊天区域 =====

# 优先显示历史对话查看
if render_history_view():
    pass

# 显示当前面试消息（缓存）
elif st.session_state.cached_messages:
    for role, content in st.session_state.cached_messages:
        render_chat_message(role, content)

    if st.session_state.get("processing"):
        # 用户消息已显示，流式展示节点思考进度并恢复执行
        try:
            do_resume_interview(st.session_state.pending_input)
        except Exception as e:
            logger.exception("处理候选人回答时发生异常")
            pending = st.session_state.pending_input
            # 回滚刚追加的用户临时消息，保持会话可重试
            if st.session_state.cached_messages and st.session_state.cached_messages[-1] == ("user", pending):
                st.session_state.cached_messages.pop()
            st.session_state.last_error = f"处理出错: {e}"
            st.session_state.failed_input = pending
            st.session_state.processing = False
            st.session_state.pending_input = None
            st.session_state.awaiting_input = True
            st.rerun()

        st.session_state.processing = False
        st.session_state.pending_input = None
        st.session_state.last_error = ""
        st.session_state.failed_input = None
        st.rerun()

    if st.session_state.get("last_error"):
        st.error(st.session_state.last_error)
        if st.session_state.get("failed_input") and st.button("重试上一条回答"):
            st.session_state.cached_messages.append(("user", st.session_state.failed_input))
            st.session_state.pending_input = st.session_state.failed_input
            st.session_state.processing = True
            st.session_state.last_error = ""
            st.rerun()

    if st.session_state.interview_finished:
        st.success("面试已结束！")
        values = _current_state_values()
        _render_report_download(
            st.session_state.cached_messages,
            jd=st.session_state.get("history_jd", ""),
            weak_points=values.get("weak_points", []),
            date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            key="download_current_report",
        )
        if st.button("重新开始"):
            reset_interview_state()
            st.rerun()

    elif st.session_state.awaiting_input:
        user_input = st.chat_input("请输入你的回答...")
        if user_input:
            # 立即显示用户消息，再交给 AI 处理
            st.session_state.cached_messages.append(("user", user_input))
            st.session_state.pending_input = user_input
            st.session_state.processing = True
            st.session_state.last_error = ""
            st.rerun()

# 面试未开始 → 欢迎界面
elif not st.session_state.interview_started:
    st.markdown("""
    ## 欢迎使用 MockInterview Pro

    请提供岗位描述（JD，必填）和个人简历（可选），开始高度定制化的模拟面试。

    支持的输入方式：
    - **上传文件**：PDF / TXT / Markdown（支持一键同步入库到 RAG 知识库）
    - **手动粘贴**：直接将文本粘贴到下方输入框
    """)

    # 继续未完成的面试（SqliteSaver 断点续传）
    unfinished_sessions = _load_unfinished_sessions()
    if unfinished_sessions:
        with st.expander("继续未完成的面试", expanded=True):
            for sess in unfinished_sessions:
                col_info, col_btn = st.columns([4, 1])
                with col_info:
                    st.markdown(f"**{sess.get('jd_summary') or '未命名岗位'}**")
                    st.caption(f"最近更新: {sess.get('updated_at', '')}")
                with col_btn:
                    if st.button("继续", key=f"resume_session_{sess['thread_id']}"):
                        if do_load_session(sess["thread_id"]):
                            st.rerun()

    # 面试设置（默认折叠）
    with st.expander("面试设置", expanded=False):
        col_set1, col_set2 = st.columns(2)
        with col_set1:
            default_num = int(st.session_state.get("num_questions", DEFAULT_NUM_QUESTIONS))
            default_num = min(max(default_num, 3), 8)
            num_questions = st.slider("面试题数", min_value=3, max_value=8, value=default_num)
            cur_diff = st.session_state.get("difficulty", DEFAULT_DIFFICULTY)
            diff_idx = _DIFFICULTY_OPTIONS.index(cur_diff) if cur_diff in _DIFFICULTY_OPTIONS else 1
            difficulty = st.selectbox("面试难度", _DIFFICULTY_OPTIONS, index=diff_idx)
        with col_set2:
            cur_style = st.session_state.get("interview_style", DEFAULT_INTERVIEW_STYLE)
            style_idx = _STYLE_OPTIONS.index(cur_style) if cur_style in _STYLE_OPTIONS else 0
            interview_style = st.selectbox("面试风格", _STYLE_OPTIONS, index=style_idx)
            default_probe = int(st.session_state.get("max_probe_per_question", DEFAULT_MAX_PROBE_PER_QUESTION))
            default_probe = min(max(default_probe, 1), 4)
            max_probe = st.slider("单题最大追问次数（含提示引导）", min_value=1, max_value=4, value=default_probe)
        st.session_state.num_questions = num_questions
        st.session_state.difficulty = difficulty
        st.session_state.interview_style = interview_style
        st.session_state.max_probe_per_question = max_probe

    col_jd, col_resume = st.columns(2)
    with col_jd:
        st.subheader("岗位描述 (JD) *")
        uploaded_jd = render_file_uploader(
            label="上传 JD 文件 (PDF/TXT/MD)",
            key="jd_uploader",
            allow_rag_sync=True,
        )
        jd_file_obj = st.session_state.get("jd_uploader")
        jd_file_id = getattr(jd_file_obj, "file_id", None)
        if uploaded_jd and jd_file_id != st.session_state.get("last_jd_file_id"):
            st.session_state.jd_text = uploaded_jd
            st.session_state["jd_input_area"] = uploaded_jd
            st.session_state["last_jd_file_id"] = jd_file_id

        jd_input = st.text_area(
            "粘贴 JD 文本",
            value=st.session_state.jd_text,
            height=200,
            placeholder="请粘贴岗位描述（JD）...",
            key="jd_input_area",
        )

    with col_resume:
        st.subheader("个人简历 (可选)")
        uploaded_resume = render_file_uploader(
            label="上传简历文件 (PDF/TXT/MD)",
            key="resume_uploader",
            allow_rag_sync=False,
        )
        resume_file_obj = st.session_state.get("resume_uploader")
        resume_file_id = getattr(resume_file_obj, "file_id", None)
        if uploaded_resume and resume_file_id != st.session_state.get("last_resume_file_id"):
            st.session_state.resume_text = uploaded_resume
            st.session_state["resume_input_area"] = uploaded_resume
            st.session_state["last_resume_file_id"] = resume_file_id

        resume_input = st.text_area(
            "粘贴简历文本（可选）",
            value=st.session_state.resume_text,
            height=200,
            placeholder="可选：粘贴个人简历或核心项目经历，面试官将结合简历针对性提问...",
            key="resume_input_area",
        )

    if st.button("开始面试", type="primary", disabled=not jd_input.strip()):
        if jd_input.strip():
            st.session_state.jd_text = jd_input.strip()
            st.session_state.resume_text = resume_input.strip()
            try:
                do_start_interview()
            except Exception as e:
                logger.exception("启动面试失败")
                st.error(f"启动面试失败: {e}")
                st.session_state.interview_started = False
                st.stop()
            st.session_state.awaiting_input = True
            st.rerun()
