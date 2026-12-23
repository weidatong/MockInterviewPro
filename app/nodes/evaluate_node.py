"""
评估回答，决定路由 (追问/提示引导/换题/调工具/结束)
"""
from datetime import datetime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.config import llm
from app.logger import get_logger
from app.prompts.evaluate_prompt import EVALUATE_SYSTEM_PROMPT, EvaluationResult
from app.state import InterviewState

logger = get_logger(__name__)

# 单题最大追问次数（probe + hint 共享），防止候选人反复答错导致无限卡在同一题
MAX_PROBE_PER_QUESTION = 2

# 绑定结构化输出
structured_evaluator = llm.with_structured_output(EvaluationResult)


def evaluate_answer_node(state: InterviewState):
    """
    评估节点：根据候选人回答质量决定下一步路由
    :param state: 当前状态
    :return: 更新后的状态字段（含路由决策）
    """
    idx = state.get("current_question_index", 0)
    probe_count = state.get("probe_count", 0)
    plan = state.get("interview_plan", [])
    knowledge_points = state.get("knowledge_points", [])

    max_probe = state.get("max_probe_per_question", MAX_PROBE_PER_QUESTION)
    if not isinstance(max_probe, int) or max_probe < 0:
        max_probe = MAX_PROBE_PER_QUESTION
    difficulty = state.get("difficulty", "中级")
    interview_style = state.get("interview_style", "标准")

    main_question = plan[idx] if idx < len(plan) else "面试已结束"
    # 当前正在作答的具体问题：追问 / 提示引导轮次下为追问内容，否则为主问题
    active_question = (state.get("active_question") or "").strip() or main_question
    current_kp = knowledge_points[idx] if idx < len(knowledge_points) else []
    kp_text = "、".join(current_kp) if isinstance(current_kp, list) else str(current_kp)

    # 获取候选人最新回答（限制单次输入长度防止 Token 膨胀）
    human_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    last_answer = (human_msgs[-1].content or "")[:3000] if human_msgs else ""

    # 仅在本轮确实调用过工具时，才把最新一条 ToolMessage 纳入评估上下文
    tool_called = bool(state.get("tool_called_this_turn", False))
    tool_context = ""
    if tool_called:
        tool_msgs = [m for m in state.get("messages", []) if isinstance(m, ToolMessage)]
        if tool_msgs:
            last_tool = tool_msgs[-1]
            tool_context = f"\n\n工具执行结果({last_tool.name}):\n{str(last_tool.content)[:1500]}"

    # 调用 LLM 进行结构化评估（同时提供主问题与当前正在作答的问题）
    human_prompt = (
        f"主问题：{main_question}\n"
        f"当前正在作答的问题：{active_question}\n"
        f"候选人回答：{last_answer}\n"
        f"面试难度：{difficulty}；面试风格：{interview_style}"
        f"{tool_context}"
    )
    result: EvaluationResult = structured_evaluator.invoke([
        {"role": "system", "content": EVALUATE_SYSTEM_PROMPT},
        {"role": "user", "content": human_prompt},
    ])

    all_asked = idx >= len(plan) - 1
    now_str = datetime.now().strftime("%H:%M:%S")

    # 1) 尚未调过工具且模型判定需要调用工具
    # 注意：此时尚未获得代码/工具的最终验证结果，暂不把当前知识点记入 weak_points，
    #      待工具执行完毕回到评估节点后，再依据结合工具结果的 is_correct 决定是否记录。
    if not tool_called and result.need_tool_call:
        tool_name = result.tool_name or "execute_python_code"
        tool_input = (result.tool_input or "").strip()
        log_entry = {
            "time": now_str,
            "stage": "evaluate",
            "action": f"决定调用工具: {tool_name}",
            "detail": f"原因: {result.feedback or '需要验证回答'}\n输入: {tool_input[:200] or '(使用候选人原始回答)'}",
        }
        logger.info("第 %s 题需要调用工具 %s", idx + 1, tool_name)
        return {
            "messages": [AIMessage(content=f"正在调用工具 `{tool_name}` 进行验证...")],
            "current_stage": "evaluate",
            "route_decision": "tools",
            "tool_name": tool_name,
            "tool_input": tool_input,
            "tool_logs": [log_entry],
        }

    # 2) 确认本轮不再路由到 tools 后，再更新薄弱知识点
    weak_points = list(state.get("weak_points", []))
    if not result.is_correct and kp_text and kp_text not in weak_points:
        weak_points.append(kp_text)

    # 3) 回答不佳（完全答偏/表示不会）→ 提示与降维引导；回答正确但浅显 → 深度追问
    wants_hint = (not result.is_correct) and bool(getattr(result, "need_hint", False))
    wants_probe = bool(result.need_deep_probe) or not result.is_correct
    can_probe = probe_count < max_probe

    if wants_hint and can_probe:
        log_entry = {
            "time": now_str,
            "stage": "evaluate",
            "action": f"第 {idx + 1} 题 → 提示与降维引导 ({probe_count + 1}/{max_probe})",
            "detail": f"is_correct={result.is_correct}, feedback={result.feedback}",
        }
        return {
            "messages": [AIMessage(content=result.feedback or "看起来这道题有些卡壳，我换个角度给你一点提示。")],
            "current_stage": "evaluate",
            "weak_points": weak_points,
            "route_decision": "hint",
            "tool_called_this_turn": False,
            "tool_logs": [log_entry],
        }

    if wants_probe and can_probe:
        log_entry = {
            "time": now_str,
            "stage": "evaluate",
            "action": f"第 {idx + 1} 题 → 深度追问 ({probe_count + 1}/{max_probe})",
            "detail": f"is_correct={result.is_correct}, feedback={result.feedback}",
        }
        return {
            "messages": [AIMessage(content=result.feedback or "回答还不够深入，我再追问一个细节。")],
            "current_stage": "evaluate",
            "weak_points": weak_points,
            "route_decision": "probe",
            "tool_called_this_turn": False,
            "tool_logs": [log_entry],
        }

    # 4) 回答合格，或已达到单题最大追问次数 → 进入下一题或复盘
    if wants_probe and not can_probe:
        transition_note = f"{result.feedback}\n\n（本题追问已达上限，我们进入下一步。）"
        decision_reason = f"第 {idx + 1} 题追问达上限({max_probe}) → 推进流程"
    else:
        transition_note = result.feedback or ("所有问题已答完，准备复盘。" if all_asked else "回答不错，我们继续下一题。")
        decision_reason = f"第 {idx + 1} 题通过 → {'生成复盘' if all_asked else '下一题'}"

    log_entry = {
        "time": now_str,
        "stage": "evaluate",
        "action": decision_reason,
        "detail": f"is_correct={result.is_correct}, feedback={result.feedback}",
    }

    if all_asked:
        return {
            "messages": [AIMessage(content=transition_note)],
            "current_stage": "evaluate",
            "weak_points": weak_points,
            "route_decision": "review",
            "tool_called_this_turn": False,
            "tool_logs": [log_entry],
        }

    return {
        "messages": [AIMessage(content=transition_note)],
        "current_stage": "evaluate",
        "current_question_index": idx + 1,
        "active_question": "",
        "probe_count": 0,
        "weak_points": weak_points,
        "route_decision": "ask",
        "tool_called_this_turn": False,
        "tool_logs": [log_entry],
    }


def route_after_evaluation(state: InterviewState) -> str:
    """
    根据评估结果的路由决策，决定下一步走向
    :param state: 当前状态
    :return: 下一个节点名称
    """
    return state.get("route_decision", "ask")
