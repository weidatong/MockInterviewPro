"""
评估回答质量的 Prompt (含结构化输出 Schema)
"""
from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate


class EvaluationResult(BaseModel):
    """评估候选人回答的结构化输出"""
    is_correct: bool = Field(description="回答是否基本正确")
    need_deep_probe: bool = Field(description="是否需要基于 JD 进行深度追问")
    need_tool_call: bool = Field(description="是否需要调用工具(如执行代码/联网查证)")
    tool_name: str = Field(
        default="",
        description="需要调用的工具名称：仅限 execute_python_code 或 search_from_web",
    )
    tool_input: str = Field(
        default="",
        description="传给工具的纯输入：调用 execute_python_code 时仅填可直接运行的纯 Python 代码（可附简单测试断言）；调用 search_from_web 时填简洁的搜索关键词",
    )
    feedback: str = Field(description="对候选人回答的简短评价")


class EvaluateOutput(BaseModel):
    """LLM 分析 JD 后的结构化输出"""
    interview_plan: List[str] = Field(description="针对 JD 生成的 5 个核心面试问题")
    knowledge_points: List[str] = Field(description="每个问题对应的知识点（与 interview_plan 一一对应）")


EVALUATE_SYSTEM_PROMPT = """你是一位严格且专业的技术面试官。请评估候选人的回答质量。

评估标准：
1. 判断候选人的回答是否正确、完整（is_correct）
2. 判断是否需要基于回答进行深度追问（need_deep_probe：如果回答流于表面、缺少底层原理或边界条件）
3. 判断是否需要调用外部工具验证（need_tool_call）：
   - 若候选人提交了 Python 代码/算法实现且需要运行判题：设置 tool_name="execute_python_code"，并在 tool_input 中仅提取纯 Python 代码（不要包含自然语言解释，可补充简短测试调用）。
   - 若候选人提到了需要查证的新技术、开源框架版本或事实细节：设置 tool_name="search_from_web"，并在 tool_input 中填写简洁的搜索查询词。
   - 若已提供工具执行结果，请直接结合工具结果给出最终判断，不要再次要求调用工具。
4. 给出简短且有建设性的反馈（feedback）。"""


def get_evaluate_prompt_template() -> ChatPromptTemplate:
    """获取评估 Prompt 模板"""
    return ChatPromptTemplate.from_messages([
        ("system", EVALUATE_SYSTEM_PROMPT),
        ("human", "问题：{question}\n\n候选人回答：{answer}")
    ])
