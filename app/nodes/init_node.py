"""
解析JD，生成面试计划（结合跨会话历史薄弱点）
"""
from datetime import datetime
from typing import List, Optional

from langchain_core.messages import AIMessage

from app.config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_INTERVIEW_STYLE,
    DEFAULT_MAX_PROBE_PER_QUESTION,
    DEFAULT_NUM_QUESTIONS,
    llm,
)
from app.logger import get_logger
from app.memory.long_term import load_historical_weak_points
from app.prompts.evaluate_prompt import EvaluateOutput
from app.prompts.init_prompt import INIT_HUMAN_TEMPLATE, INIT_SYSTEM_PROMPT
from app.state import InterviewState

logger = get_logger(__name__)

structured_llm = llm.with_structured_output(EvaluateOutput)


def interview_init_node(state: InterviewState):
    """
    初始化节点：读取跨会话历史薄弱点，解析 JD 与可选简历生成面试计划
    :param state: 当前状态（包含 jd 字段、可选 resume 字段、面试参数）
    :return: 更新后的状态字段
    """
    historical_wps = state.get("historical_weak_points")
    if historical_wps is None:
        historical_wps = load_historical_weak_points(
            user_id=state.get("user_id", "default")
        )

    num_questions = state.get("num_questions", DEFAULT_NUM_QUESTIONS)
    difficulty = state.get("difficulty", DEFAULT_DIFFICULTY)
    interview_style = state.get("interview_style", DEFAULT_INTERVIEW_STYLE)
    max_probe_per_question = state.get("max_probe_per_question", DEFAULT_MAX_PROBE_PER_QUESTION)

    resume_text = (state.get("resume") or "").strip()
    plan = analyze_jd(
        state['jd'],
        resume=resume_text,
        historical_weak_points=historical_wps,
        num_questions=num_questions,
        difficulty=difficulty,
        interview_style=interview_style,
    )
    logger.info("面试计划生成完毕: %s", plan.interview_plan)

    greeting_parts = ["你好，我已经读取你的岗位描述（JD）"]
    if resume_text:
        greeting_parts.append("和个人简历")
    greeting = "".join(greeting_parts) + "，准备开始面试。"

    if historical_wps:
        wp_preview = "、".join(historical_wps[:5])
        greeting += f"\n\n结合你过往面试记录中的薄弱知识点（{wp_preview}），本次面试会重点关注相关掌握情况。"

    detail_parts = []
    if resume_text:
        detail_parts.append(f"已结合简历 ({len(resume_text)} 字)")
    detail_parts.append(
        f"已加载历史薄弱点: {'、'.join(historical_wps[:5])}"
        if historical_wps else "无历史薄弱点记录"
    )
    detail_parts.append(f"题数={num_questions} | 难度={difficulty} | 风格={interview_style}")
    log_entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "stage": "init",
        "action": f"JD 解析完成，生成 {len(plan.interview_plan)} 道核心题",
        "detail": " | ".join(detail_parts),
    }

    return {
        "messages": [AIMessage(content=greeting)],
        "interview_plan": plan.interview_plan,
        "knowledge_points": plan.knowledge_points,
        "current_stage": "init",
        "current_question_index": 0,
        "active_question": "",
        "probe_count": 0,
        "weak_points": [],
        "historical_weak_points": historical_wps,
        "tool_called_this_turn": False,
        "tool_logs": [log_entry],
        "num_questions": num_questions,
        "difficulty": difficulty,
        "interview_style": interview_style,
        "max_probe_per_question": max_probe_per_question,
    }


def ask_question_node(state: InterviewState):
    """
    提问节点：从 interview_plan 中取出当前问题并提问
    :param state: 当前状态
    :return: 更新后的状态字段
    """
    plan = state.get("interview_plan", [])
    idx = state.get("current_question_index", 0)

    if idx >= len(plan):
        return {
            "messages": [AIMessage(content="所有问题已问完，准备生成复盘报告。")],
            "current_stage": "finish",
        }

    question = plan[idx]

    return {
        "messages": [AIMessage(content=f"问题：{question}")],
        "current_stage": "ask",
        "active_question": question,
        "probe_count": 0,
        "tool_called_this_turn": False,
    }


def analyze_jd(
    jd: str,
    resume: str = "",
    historical_weak_points: Optional[List[str]] = None,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    difficulty: str = DEFAULT_DIFFICULTY,
    interview_style: str = DEFAULT_INTERVIEW_STYLE,
) -> EvaluateOutput:
    """
    调用 LLM 分析 JD、可选简历与历史薄弱点，生成面试问题和对应知识点
    :param jd: 岗位描述文本
    :param resume: 候选人简历文本（可选）
    :param historical_weak_points: 跨会话历史薄弱知识点列表
    :param num_questions: 面试题数
    :param difficulty: 面试难度
    :param interview_style: 面试风格
    :return: 结构化输出（问题列表 + 知识点列表）
    """
    history_hint = (
        "、".join(historical_weak_points[:6])
        if historical_weak_points else "（暂无历史记录）"
    )
    resume_content = resume.strip()[:2500] if resume and resume.strip() else "（未提供）"

    system_prompt = INIT_SYSTEM_PROMPT.format(
        num_questions=num_questions,
        difficulty=difficulty,
        interview_style=interview_style,
    )
    human_prompt = INIT_HUMAN_TEMPLATE.format(
        jd=jd,
        resume=resume_content,
        history_hint=history_hint,
        num_questions=num_questions,
        difficulty=difficulty,
        interview_style=interview_style,
    )
    result = structured_llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": human_prompt},
    ])
    return result
