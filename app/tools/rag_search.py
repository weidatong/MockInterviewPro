"""
RAG 检索器工具
"""
from typing import Any, List

from langchain_core.tools import tool

from app.rag.retriever import Retriever


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """兼容 dict 与 pymilvus 结果对象 / MagicMock 的字段读取"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        value = getattr(obj, key, default)
        return value
    except Exception:
        return default


def format_retrieval_results(results: List[Any]) -> str:
    """
    将 Retriever.retrieve() 的结构化命中列表格式化为干净的可读文本。
    仅提取 entity.text 与 entity.source（及可选相似度），过滤空内容。
    """
    if not results:
        return ""

    blocks = []
    for idx, item in enumerate(results, 1):
        entity = _get_field(item, "entity", None)
        if entity is None:
            continue

        text = _get_field(entity, "text", "") or ""
        text = str(text).strip()
        if not text:
            continue

        source = _get_field(entity, "source", "") or "unknown"
        source = str(source).strip() or "unknown"

        meta_parts = [f"来源: {source}"]
        distance = _get_field(item, "distance", None)
        if isinstance(distance, (int, float)):
            meta_parts.append(f"相似度: {distance:.3f}")

        blocks.append(f"[{len(blocks) + 1}] {text}\n（{'，'.join(meta_parts)}）")

    return "\n\n".join(blocks)


@tool
def rag_search(query: str) -> str:
    """
    根据查询问题返回相关文档的干净文本片段（含来源标注）
    :param query: 查询问题
    :return: 格式化后的相关文档文本
    """
    retriever = Retriever()
    results = retriever.retrieve(query)
    return format_retrieval_results(results)
