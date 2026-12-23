"""
长对话上下文摘要机制

当消息条数或总字符数超过阈值时，调用 LLM 将早期问答浓缩为简洁摘要，
供 probe_node / review_node 注入上下文，替代粗暴的字符截断。
"""
from typing import Any, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.logger import get_logger

logger = get_logger(__name__)

# 触发摘要的阈值
SUMMARY_MESSAGE_THRESHOLD = 10
SUMMARY_CHAR_THRESHOLD = 4000
# 保留最近若干条完整消息不参与摘要
KEEP_RECENT_MESSAGES = 6
# 摘要正文最大长度（防止摘要本身过长）
MAX_SUMMARY_CHARS = 1200

_READY_MESSAGE = "你好，我准备好了，请开始面试。"

SUMMARY_SYSTEM_PROMPT = """你是一位面试记录整理助手。请把早期的模拟面试对话浓缩为简洁摘要。

要求：
1. 保留已考察的知识点与对应问题主题
2. 概括候选人的表现优劣（哪些回答正确、哪些存在明显缺口）
3. 列出暴露出的问题或薄弱点
4. 使用 3~6 条要点，中文输出，总长度不超过 300 字
5. 只输出摘要正文，不要输出多余解释"""

SUMMARY_HUMAN_TEMPLATE = """已有历史摘要（可为空）：
{existing_summary}

需要压缩的早期对话：
{conversation_text}

请输出更新后的简洁摘要："""


def _message_content(msg: Any) -> str:
    content = getattr(msg, "content", "") or ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _is_summarizable(msg: Any) -> bool:
    """仅保留候选人 / 面试官的文本消息，跳过工具原始返回与系统占位消息"""
    if isinstance(msg, HumanMessage):
        return _message_content(msg).strip() not in ("", _READY_MESSAGE)
    if isinstance(msg, AIMessage):
        return bool(_message_content(msg).strip())
    return False


def total_message_chars(messages: List[BaseMessage]) -> int:
    """统计对话消息总字符数"""
    return sum(len(_message_content(m)) for m in messages or [])


def should_summarize(
    messages: List[BaseMessage],
    max_messages: int = SUMMARY_MESSAGE_THRESHOLD,
    max_chars: int = SUMMARY_CHAR_THRESHOLD,
) -> bool:
    """判断当前对话是否超过摘要阈值"""
    messages = messages or []
    if len(messages) > max_messages:
        return True
    if total_message_chars(messages) > max_chars:
        return True
    return False


def render_conversation(messages: List[BaseMessage]) -> str:
    """把消息列表渲染为便于 LLM 阅读的纯文本"""
    lines = []
    for msg in messages or []:
        if not _is_summarizable(msg):
            continue
        content = _message_content(msg).strip()
        if isinstance(msg, HumanMessage):
            lines.append(f"候选人：{content[:600]}")
        else:
            lines.append(f"面试官：{content[:600]}")
    return "\n".join(lines)


def summarize_messages(
    messages: List[BaseMessage],
    existing_summary: str = "",
    llm: Any = None,
) -> str:
    """
    调用 LLM 生成摘要。失败时抛出异常，由调用方决定降级策略。
    """
    if llm is None:
        from app.config import get_llm

        llm = get_llm()

    # 仅压缩早期消息，保留最近若干条完整问答
    early_messages = messages[:-KEEP_RECENT_MESSAGES] if len(messages) > KEEP_RECENT_MESSAGES else messages
    conversation_text = render_conversation(early_messages)
    if not conversation_text:
        return existing_summary or ""

    prompt = SUMMARY_HUMAN_TEMPLATE.format(
        existing_summary=(existing_summary or "（无）"),
        conversation_text=conversation_text[:6000],
    )
    messages_payload = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        response = llm.invoke(messages_payload, config={"tags": ["internal_summary"]})
    except TypeError:
        response = llm.invoke(messages_payload)
    summary = _message_content(response).strip()
    if not summary:
        return existing_summary or ""
    return summary[:MAX_SUMMARY_CHARS]


def update_conversation_summary(
    state: dict,
    llm: Any = None,
    max_messages: int = SUMMARY_MESSAGE_THRESHOLD,
    max_chars: int = SUMMARY_CHAR_THRESHOLD,
) -> str:
    """
    按需更新会话摘要。任何异常都安全降级，返回已有摘要（不会中断主流程）。
    """
    existing_summary = (state.get("conversation_summary") or "").strip()
    messages = state.get("messages", []) or []

    if not should_summarize(messages, max_messages=max_messages, max_chars=max_chars):
        return existing_summary

    try:
        return summarize_messages(messages, existing_summary=existing_summary, llm=llm)
    except Exception as e:
        logger.warning("生成对话摘要失败，已降级为原有上下文截断逻辑: %s", e)
        return existing_summary


def build_context_text(
    messages: List[BaseMessage],
    summary: str = "",
    recent_count: int = KEEP_RECENT_MESSAGES,
) -> str:
    """
    构造注入 Prompt 的对话上下文：优先使用摘要 + 最近若干轮完整问答，
    无摘要时退回最近若干轮对话的字符截断。
    """
    messages = messages or []
    recent = messages[-recent_count:] if recent_count > 0 else messages
    recent_text = render_conversation(recent)

    if summary:
        parts = [f"早期对话摘要：\n{summary}"]
        if recent_text:
            parts.append(f"最近对话：\n{recent_text}")
        return "\n\n".join(parts)

    return recent_text
