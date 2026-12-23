"""
深度追问节点(结合RAG)
"""
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage

from app.config import DEFAULT_DIFFICULTY, DEFAULT_INTERVIEW_STYLE, llm
from app.logger import get_logger
from app.memory.summarizer import build_context_text, update_conversation_summary
from app.prompts.probe_prompt import PROBE_SYSTEM_PROMPT, PROBE_HUMAN_TEMPLATE
from app.state import InterviewState
from app.tools.rag_search import rag_search

logger = get_logger(__name__)

# 面试官提问消息前缀（用于识别追问 / 提示引导）
_QUESTION_PREFIXES = ("追问：", "追问", "提示与引导：", "提示与引导")


def _extract_question_text(content: str) -> str:
    """剥离面试官消息前缀，返回纯问题文本"""
    text = (content or "").strip()
    for prefix in _QUESTION_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def probe_node(state: InterviewState):
    """
    深度追问节点：根据候选人回答中的薄弱点，动态检索 RAG 知识库并生成针对性追问
    :param state: 当前状态
    :return: 包含追问问题的 AI 消息及更新后的 probe_count
    """
    idx = state.get("current_question_index", 0)
    probe_count = state.get("probe_count", 0)
    plan = state.get("interview_plan", [])
    knowledge_points = state.get("knowledge_points", [])

    current_question = plan[idx] if idx < len(plan) else ""
    active_question = (state.get("active_question") or "").strip() or current_question
    current_kp_raw = knowledge_points[idx] if idx < len(knowledge_points) else []
    current_kp = "、".join(current_kp_raw) if isinstance(current_kp_raw, list) else str(current_kp_raw)

    difficulty = state.get("difficulty", DEFAULT_DIFFICULTY)
    interview_style = state.get("interview_style", DEFAULT_INTERVIEW_STYLE)

    # 获取候选人最新回答
    human_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    last_answer = human_msgs[-1].content if human_msgs else ""

    # 获取薄弱点
    weak_points = state.get("weak_points", [])

    # 长对话摘要：超过阈值时压缩早期问答；失败自动降级为原有截断逻辑
    summary = update_conversation_summary(state, llm=llm)
    conversation_history = build_context_text(
        state.get("messages", []), summary=summary, recent_count=6
    ) or "暂无"

    # 结合当前问题、知识点与候选人回答动态构造 RAG 检索词
    rag_query = f"{current_kp} {active_question} {last_answer[:150]}".strip()
    rag_context = ""
    rag_status = "未命中或跳过"
    try:
        rag_result = rag_search.invoke(rag_query)
        rag_context = str(rag_result).strip()[:1200]
        rag_status = f"命中知识库 ({len(rag_context)} 字符)" if rag_context else "知识库无匹配结果"
    except Exception as e:
        logger.warning("RAG 检索失败（将降级为纯 LLM 追问）: %s", e)
        rag_context = ""
        rag_status = f"RAG 不可用，已降级 ({type(e).__name__})"

    # 构造追问 prompt
    probe_prompt = PROBE_HUMAN_TEMPLATE.format(
        question=current_question,
        active_question=active_question,
        answer=last_answer,
        weak_points="、".join(weak_points) if weak_points else "回答不够深入",
        knowledge_points=current_kp if current_kp else "",
        difficulty=difficulty,
        interview_style=interview_style,
        conversation_history=conversation_history,
        rag_context=rag_context or "（暂无额外参考资料）",
    )

    # 调用 LLM 生成追问
    response = llm.invoke([
        {"role": "system", "content": PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": probe_prompt},
    ])

    probe_question = _extract_question_text(response.content if hasattr(response, 'content') else str(response))
    log_entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "stage": "probe",
        "action": f"RAG 检索与深度追问 (第 {probe_count + 1} 次)",
        "detail": f"Query: {rag_query[:120]}\n状态: {rag_status}",
    }

    return {
        "messages": [AIMessage(content=f"追问：{probe_question}")],
        "current_stage": "probe",
        "active_question": probe_question,
        "probe_count": probe_count + 1,
        "tool_called_this_turn": False,
        "conversation_summary": summary,
        "tool_logs": [log_entry],
    }
