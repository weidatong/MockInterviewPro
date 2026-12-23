"""
生成最终复盘报告（结合跨会话历史薄弱点并持久化本场薄弱点）
"""
from langchain_core.messages import AIMessage, HumanMessage

from app.config import llm
from app.logger import get_logger
from app.memory.long_term import save_session_weak_points
from app.memory.summarizer import update_conversation_summary
from app.prompts.review_prompt import REVIEW_SYSTEM_PROMPT, REVIEW_HUMAN_TEMPLATE
from app.state import InterviewState

logger = get_logger(__name__)


def review_node(state: InterviewState):
    """
    复盘节点：面试结束后，结合本次与历史薄弱点生成深度复盘报告，并持久化本场薄弱点
    :param state: 当前状态（包含完整消息历史、薄弱点列表）
    :return: 包含复盘报告的 AI 消息
    """
    messages = state.get("messages", [])
    qa_records = _extract_qa_pairs(messages, state.get("interview_plan", []))
    weak_points = state.get("weak_points", [])
    historical_weak_points = state.get("historical_weak_points", [])

    # 长对话摘要：超过阈值时压缩早期问答；失败自动降级为原有截断逻辑
    summary = update_conversation_summary(state, llm=llm)

    if not qa_records:
        qa_records = [{"question": "未记录问题", "answer": ""}]

    # 有摘要时保留最近 12 轮完整问答，避免上下文重复膨胀
    recent_records = qa_records[-12:] if summary else qa_records[-15:]
    qa_text = "\n\n".join([
        f"**问题 {i + 1}**: {qa['question'][:300]}\n**回答**: {(qa['answer'][:800] + '...(已截断)') if len(qa['answer']) > 800 else (qa['answer'] or '（未回答）')}"
        for i, qa in enumerate(recent_records)
    ])
    if len(qa_text) > 8000:
        qa_text = qa_text[:8000] + "\n\n...（早期问答记录已裁剪以控制上下文长度）"
    weak_points_text = "\n".join([f"- {wp}" for wp in weak_points]) if weak_points else "（无显著薄弱点）"
    historical_weak_points_text = (
        "\n".join([f"- {wp}" for wp in historical_weak_points])
        if historical_weak_points else "（首次面试或暂无历史记录）"
    )

    prompt = REVIEW_HUMAN_TEMPLATE.format(
        jd=state.get("jd", "（未提供）"),
        conversation_summary=summary or "（暂无摘要）",
        qa_records=qa_text,
        weak_points_text=weak_points_text,
        historical_weak_points_text=historical_weak_points_text,
    )

    response = llm.invoke([
        {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ])

    report_content = response.content if hasattr(response, 'content') else str(response)

    # 持久化本场暴露的薄弱点，供后续面试读取
    if weak_points:
        save_session_weak_points(weak_points, user_id=state.get("user_id", "default"))

    logger.info("面试复盘报告生成完毕，薄弱点数量: %s", len(weak_points))

    return {
        "messages": [AIMessage(content=f"## 面试复盘报告\n\n{report_content}")],
        "current_stage": "review",
        "conversation_summary": summary,
    }


def _extract_qa_pairs(messages, interview_plan):
    """
    从消息历史中提取 QA 对
    """
    qa_pairs = []
    last_question = ""

    for msg in messages:
        if isinstance(msg, AIMessage):
            content = msg.content or ""
            if content.startswith("问题："):
                last_question = content.replace("问题：", "", 1).strip()
            elif content.startswith("追问：") or content.startswith("追问"):
                last_question = content.replace("追问：", "", 1).strip()
            elif content.startswith("提示与引导："):
                last_question = content.replace("提示与引导：", "", 1).strip()
        elif isinstance(msg, HumanMessage):
            content = msg.content or ""
            if content in ("你好，我准备好了，请开始面试。",):
                continue
            if last_question:
                qa_pairs.append({"question": last_question, "answer": content})
                last_question = ""

    if not qa_pairs and interview_plan:
        human_msgs = [m for m in messages if isinstance(m, HumanMessage)
                      and m.content not in ("你好，我准备好了，请开始面试。",)]
        for i, q in enumerate(interview_plan):
            answer = human_msgs[i].content if i < len(human_msgs) else ""
            qa_pairs.append({"question": q, "answer": answer})

    return qa_pairs
