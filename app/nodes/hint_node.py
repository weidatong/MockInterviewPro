"""
提示与降维引导节点（候选人回答不佳时给出提示并降低问题难度）
"""
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage

from app.config import DEFAULT_DIFFICULTY, DEFAULT_INTERVIEW_STYLE, llm
from app.logger import get_logger
from app.memory.summarizer import build_context_text, update_conversation_summary
from app.prompts.hint_prompt import HINT_HUMAN_TEMPLATE, HINT_SYSTEM_PROMPT
from app.state import InterviewState

logger = get_logger(__name__)

HINT_PREFIX = "提示与引导："
_QUESTION_PREFIXES = ("追问：", "追问", "提示与引导：", "提示与引导")


def _strip_prefix(text: str) -> str:
    content = (text or "").strip()
    if content.startswith(HINT_PREFIX):
        return content[len(HINT_PREFIX):].strip()
    for prefix in _QUESTION_PREFIXES:
        if content.startswith(prefix):
            return content[len(prefix):].strip()
    return content


def hint_node(state: InterviewState):
    """
    提示与降维引导节点：根据当前问题、候选人回答与薄弱点给出温和提示和降维引导问题
    :param state: 当前状态
    :return: 包含提示与引导问题的 AI 消息及更新后的 probe_count
    """
    idx = state.get("current_question_index", 0)
    probe_count = state.get("probe_count", 0)
    plan = state.get("interview_plan", [])
    knowledge_points = state.get("knowledge_points", [])

    main_question = plan[idx] if idx < len(plan) else ""
    active_question = (state.get("active_question") or "").strip() or main_question
    current_kp_raw = knowledge_points[idx] if idx < len(knowledge_points) else []
    current_kp = "、".join(current_kp_raw) if isinstance(current_kp_raw, list) else str(current_kp_raw)

    difficulty = state.get("difficulty", DEFAULT_DIFFICULTY)
    interview_style = state.get("interview_style", DEFAULT_INTERVIEW_STYLE)

    human_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    last_answer = human_msgs[-1].content if human_msgs else ""

    weak_points = state.get("weak_points", [])

    # 长对话摘要：超过阈值时压缩早期问答；失败自动降级为最近对话截断
    summary = update_conversation_summary(state, llm=llm)
    conversation_history = build_context_text(
        state.get("messages", []), summary=summary, recent_count=6
    ) or "暂无"

    prompt = HINT_HUMAN_TEMPLATE.format(
        question=main_question,
        active_question=active_question,
        answer=last_answer,
        weak_points="、".join(weak_points) if weak_points else "当前问题掌握不足",
        knowledge_points=current_kp if current_kp else "",
        difficulty=difficulty,
        interview_style=interview_style,
        conversation_history=conversation_history,
    )

    response = llm.invoke([
        {"role": "system", "content": HINT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ])

    raw_content = response.content if hasattr(response, "content") else str(response)
    hint_text = _strip_prefix(raw_content)

    log_entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "stage": "hint",
        "action": f"提示与降维引导 (第 {probe_count + 1} 次)",
        "detail": f"薄弱点: {'、'.join(weak_points) if weak_points else '无'}",
    }
    logger.info("第 %s 题进入提示与降维引导 (第 %s 次)", idx + 1, probe_count + 1)

    return {
        "messages": [AIMessage(content=f"{HINT_PREFIX}{hint_text}")],
        "current_stage": "hint",
        "active_question": hint_text,
        "probe_count": probe_count + 1,
        "tool_called_this_turn": False,
        "conversation_summary": summary,
        "tool_logs": [log_entry],
    }
