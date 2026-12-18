"""
联网搜索工具(封装 Tavily API)
"""
from langchain_core.tools import tool
from tavily import TavilyClient

from app.config import get_tavily_api_key


@tool
def search_from_web(question: str):
    """
    联网查找相关技术栈或验证候选人提到的技术事实。

    Args:
        question: 需要查找的问题或关键词

    Returns:
        返回最相关的搜索结果列表或错误提示
    """
    api_key = get_tavily_api_key()
    if not api_key:
        return {"error": "未配置 TAVILY_API_KEY（或 TAIL_API_KEY）环境变量，无法执行联网搜索。"}

    tavily_client = TavilyClient(api_key=api_key)
    response = tavily_client.search(question, max_results=5)
    return response




