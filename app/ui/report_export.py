"""
复盘报告导出工具（生成文件名与 Markdown 内容）
"""
from datetime import datetime
from typing import Iterable, List, Optional, Tuple


def build_report_filename(now: Optional[datetime] = None) -> str:
    """生成形如 MockInterview_复盘报告_YYYYMMDD_HHMM.md 的文件名"""
    now = now or datetime.now()
    return f"MockInterview_复盘报告_{now.strftime('%Y%m%d_%H%M')}.md"


def extract_review_report(messages: Iterable[Tuple[str, str]]) -> str:
    """从聊天消息列表中提取复盘报告正文（优先取含「面试复盘报告」的 assistant 消息）"""
    messages = list(messages or [])
    for role, content in reversed(messages):
        if role == "assistant" and "面试复盘报告" in (content or ""):
            return content.strip()
    for role, content in reversed(messages):
        if role == "assistant" and (content or "").strip():
            return content.strip()
    return ""


def build_report_markdown(
    messages: Iterable[Tuple[str, str]],
    jd: str = "",
    weak_points: Optional[List[str]] = None,
    date: str = "",
) -> str:
    """组装可下载的完整 Markdown 复盘报告"""
    report = extract_review_report(messages)

    lines = ["# MockInterview Pro 面试复盘报告"]
    meta = []
    if date:
        meta.append(f"- 面试时间：{date}")
    jd_text = (jd or "").strip()
    if jd_text:
        preview = jd_text[:200] + ("..." if len(jd_text) > 200 else "")
        meta.append(f"- 岗位描述摘要：{preview}")
    if weak_points:
        meta.append(f"- 薄弱知识点：{'、'.join(str(wp) for wp in weak_points)}")
    if meta:
        lines.extend(meta)

    body = report or "（暂无复盘报告内容）"
    return "\n".join(lines) + "\n\n---\n\n" + body
