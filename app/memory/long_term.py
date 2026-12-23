"""
长期记忆管理 (优先读取 PostgreSQL，降级使用本地 JSON 持久化跨会话 weak_points)

支持按 user_id 隔离（默认 "default"），兼容旧版纯列表 JSON 文件。
"""
import json
import os
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv(override=True)

LOCAL_MEMORY_FILE = os.getenv("LONG_TERM_MEMORY_FILE", "data/weak_points_memory.json")


def _read_raw(file_path: str) -> Dict[str, List[str]]:
    """读取本地记忆文件，统一归一化为 {user_id: [weak_points]} 结构"""
    if not os.path.exists(file_path):
        return {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}

    if isinstance(data, list):
        # 兼容旧版纯列表格式，归属 default 用户
        return {"default": [str(x).strip() for x in data if str(x).strip()]}
    if isinstance(data, dict):
        result: Dict[str, List[str]] = {}
        for key, value in data.items():
            if isinstance(value, list):
                result[str(key)] = [str(x).strip() for x in value if str(x).strip()]
        return result
    return {}


def _load_local_weak_points(file_path: str = LOCAL_MEMORY_FILE, user_id: str = "default") -> List[str]:
    return _read_raw(file_path).get(user_id or "default", [])


def _save_local_weak_points(
    weak_points: List[str],
    file_path: str = LOCAL_MEMORY_FILE,
    user_id: str = "default",
) -> None:
    if not weak_points:
        return
    data = _read_raw(file_path)
    key = user_id or "default"
    merged = list(data.get(key, []))
    for wp in weak_points:
        wp_str = str(wp).strip()
        if wp_str and wp_str not in merged:
            merged.append(wp_str)
    # 最多保留最近 30 条长期薄弱点
    data[key] = merged[-30:]

    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_historical_weak_points(
    limit_sessions: int = 5,
    file_path: str = LOCAL_MEMORY_FILE,
    user_id: str = "default",
) -> List[str]:
    """
    加载候选人跨会话的历史薄弱知识点：
    1. 优先从 PostgreSQL 的 HistoryStore 读取最近面试记录；
    2. 与本地 JSON 记忆合并去重，确保无 PG 环境下也能生效。
    """
    collected: List[str] = []
    seen = set()
    uid = user_id or "default"

    if os.getenv("POSTGRESQL_URL"):
        try:
            from app.memory.history_store import HistoryStore

            pg_wps = HistoryStore(user_id=uid).get_recent_weak_points(limit_sessions=limit_sessions)
            for wp in pg_wps:
                if wp not in seen:
                    seen.add(wp)
                    collected.append(wp)
        except Exception:
            pass

    for wp in _load_local_weak_points(file_path, user_id=uid):
        if wp not in seen:
            seen.add(wp)
            collected.append(wp)

    return collected


def save_session_weak_points(
    weak_points: List[str],
    file_path: str = LOCAL_MEMORY_FILE,
    user_id: str = "default",
) -> None:
    """持久化本场面试暴露的薄弱知识点到本地长期记忆文件（PostgreSQL 端由 HistoryStore 保存）"""
    try:
        _save_local_weak_points(weak_points, file_path=file_path, user_id=user_id)
    except Exception:
        pass
