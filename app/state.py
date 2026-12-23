"""
LangGraph State 定义 (InterviewState TypedDict)
"""
import operator
from typing import TypedDict, Annotated, Sequence, Literal

from langchain_core.messages import BaseMessage


class InterviewState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    interview_plan: list              # 面试问题计划列表
    current_stage: str                # 当前阶段: init / ask / evaluate / probe / hint / tools / review / finish
    current_question_index: int       # 当前面试问题索引（用于正确追踪到哪一题）
    active_question: str              # 当前正在作答的具体问题（主问题或追问/提示引导问题）
    probe_count: int                  # 当前题目的追问次数（probe + hint 共享，防止单题死循环）
    weak_points: list                 # 本场面试暴露的薄弱知识点列表
    historical_weak_points: list      # 跨会话长期记忆：历史薄弱知识点列表
    knowledge_points: list            # 知识点列表（与 interview_plan 一一对应）
    jd: str                           # 岗位描述原文
    resume: str                       # 候选人简历原文（可选）
    route_decision: Literal["ask", "probe", "hint", "review", "tools"]  # 评估后的路由决策
    tool_name: str                    # 需要调用的工具名称（tools 路由时使用）
    tool_input: str                   # 传给工具的输入（提取后的代码或搜索词）
    tool_called_this_turn: bool       # 本轮回答是否已经执行过工具（防止死循环）
    tool_logs: Annotated[list, operator.add]  # Agent 思考与工具调用日志（供 UI 侧边栏展示）
    conversation_summary: str         # 长对话早期问答的压缩摘要（由 summarizer 生成）
    # ===== 可配置面试参数 =====
    num_questions: int                # 面试题数（默认 5）
    difficulty: str                   # 难度：初级 / 中级 / 高级（默认 中级）
    interview_style: str              # 风格：标准 / 压力面 / 友好引导（默认 标准）
    max_probe_per_question: int       # 单题最大追问（含提示）次数（默认 2）
    # ===== 多用户隔离预留字段 =====
    user_id: str                      # 用户标识（默认 "default"）
