"""
自定义 UI 组件（折叠面板展示 Agent 思考过程、状态可视化等）
"""
import streamlit as st


def render_sidebar(state: dict):
    """
    渲染侧边栏：展示面试状态、知识图谱、薄弱点等
    :param state: 当前图状态 values
    """
    st.sidebar.title("MockInterview Pro")

    # 当前阶段
    current_stage = state.get("current_stage", "未开始")
    st.sidebar.subheader("当前阶段")
    stage_map = {
        "init": "初始化",
        "ask": "提问中",
        "evaluate": "评估中",
        "probe": "深度追问",
        "hint": "提示引导",
        "review": "生成复盘",
        "tools": "执行工具",
        "finish": "已结束",
    }
    st.sidebar.info(stage_map.get(current_stage, current_stage))

    # 面试参数
    if state.get("interview_plan"):
        st.sidebar.caption(
            f"难度: {state.get('difficulty', '中级')} | 风格: {state.get('interview_style', '标准')} "
            f"| 单题追问上限: {state.get('max_probe_per_question', 2)}"
        )

    # 进度
    plan = state.get("interview_plan", [])
    idx = state.get("current_question_index", 0)
    if plan:
        st.sidebar.subheader("面试进度")
        st.sidebar.progress(min(idx / len(plan), 1.0))
        st.sidebar.caption(f"第 {min(idx + 1, len(plan))}/{len(plan)} 题")

    # 薄弱知识点
    weak_points = state.get("weak_points", [])
    if weak_points:
        st.sidebar.subheader("本场薄弱知识点")
        for wp in weak_points:
            st.sidebar.warning(f"• {wp}")

    # 跨会话历史薄弱点（长期记忆）
    historical_wps = state.get("historical_weak_points", [])
    if historical_wps:
        with st.sidebar.expander("历史薄弱点记忆", expanded=False):
            for wp in historical_wps:
                st.caption(f"• {wp}")

    # Agent 思考与工具调用日志
    tool_logs = state.get("tool_logs", [])
    if tool_logs:
        with st.sidebar.expander(f"Agent 思考与工具日志 ({len(tool_logs)})", expanded=True):
            for entry in reversed(tool_logs[-10:]):
                st.markdown(f"**[{entry.get('time', '')}] {entry.get('action', '')}**")
                if entry.get("detail"):
                    st.caption(entry["detail"])
                st.markdown("---")

    # 面试问题计划（可折叠）
    if plan:
        with st.sidebar.expander("面试问题计划", expanded=False):
            for i, q in enumerate(plan):
                done = i < idx
                prefix = "[已完成]" if done else "[待提问]"
                st.markdown(f"{prefix} **Q{i + 1}**: {q}")

    # 消息统计
    messages = state.get("messages", [])
    st.sidebar.subheader("对话统计")
    st.sidebar.metric("消息总数", len(messages))


def render_chat_message(role: str, content: str):
    """
    统一渲染聊天消息
    :param role: 'user' 或 'assistant'
    :param content: 消息内容
    """
    with st.chat_message(role):
        if "复盘报告" in content or "##" in content:
            st.markdown(content)
        else:
            st.write(content)


def render_file_uploader(
    label: str = "上传岗位描述 JD (支持 PDF/TXT/MD)",
    key: str = "jd_uploader",
    allow_rag_sync: bool = True,
):
    """
    渲染通用文件上传组件，支持上传 JD 或简历（PDF/TXT/MD），并可选择同步入库到 RAG 知识库
    :param label: 上传框标题
    :param key: Streamlit 组件唯一 key
    :param allow_rag_sync: 是否显示同步入库到 RAG 知识库按钮
    :return: 上传的文件内容（文本）
    """
    uploaded_file = st.file_uploader(
        label,
        type=["pdf", "txt", "md"],
        key=key,
    )
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            try:
                from langchain_community.document_loaders import PDFPlumberLoader
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                loader = PDFPlumberLoader(tmp_path)
                docs = loader.load()
                os.unlink(tmp_path)
                content = "\n".join([d.page_content for d in docs])
            except Exception as e:
                st.error(f"PDF 解析失败: {e}")
                content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        else:
            content = uploaded_file.getvalue().decode("utf-8", errors="ignore")

        if allow_rag_sync and content.strip():
            if st.button("同步该文档到 RAG 知识库", key=f"sync_to_rag_{key}"):
                try:
                    from app.rag.ingest import RAGIngestor

                    with st.spinner("正在切分并向量化入库到 Milvus..."):
                        ingestor = RAGIngestor()
                        chunks_count = ingestor.ingest_text(content, source=uploaded_file.name)
                    if chunks_count:
                        st.success(f"已成功将 `{uploaded_file.name}` 写入 RAG 知识库（共 {chunks_count} 个片段）！")
                    else:
                        st.info(f"`{uploaded_file.name}` 的内容已存在于知识库中，未重复写入。")
                except Exception as e:
                    st.warning(f"RAG 入库失败（请确认 Milvus 和 Ollama 已启动）：{e}")

        return content
    return None


def render_history_panel():
    """
    渲染历史面试记录面板（侧边栏）
    仅展示过往面试列表并高亮当前选中项；对话详情统一在主区域 render_history_view 展示
    """
    history = st.session_state.get("interview_history", [])
    viewing_idx = st.session_state.get("viewing_history_index", -1)

    with st.sidebar.expander("历史面试记录", expanded=False):
        if not history:
            st.caption("暂无历史记录")
            return

        for i, record in enumerate(history):
            label = f"#{i + 1} {record.get('jd_summary', '未知')}"
            button_type = "primary" if i == viewing_idx else "secondary"
            if st.button(label, key=f"history_{i}", use_container_width=True, type=button_type):
                st.session_state.viewing_history_index = i
                st.rerun()
