"""
长期记忆管理 (优先读取 PostgreSQL，降级使用本地 JSON 持久化跨会话 weak_points)
"""
import json
import os
from typing import List

from dotenv import load_dotenv

load_dotenv(override=True)

LOCAL_MEMORY_FILE = os.getenv("LONG_TERM_MEMORY_FILE", "data/weak_points_memory.json")


def _load_local_weak_points(file_path: str = LOCAL_MEMORY_FILE) -> List[str]:
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        return []
    return []


def _save_local_weak_points(weak_points: List[str], file_path: str = LOCAL_MEMORY_FILE) -> None:
    if not weak_points:
        return
    existing = _load_local_weak_points(file_path)
    merged = list(existing)
    for wp in weak_points:
        wp_str = str(wp).strip()
        if wp_str and wp_str not in merged:
            merged.append(wp_str)
    # 最多保留最近 30 条长期薄弱点
    merged = merged[-30:]
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)


def load_historical_weak_points(limit_sessions: int = 5, file_path: str = LOCAL_MEMORY_FILE) -> List[str]:
    """
    加载候选人跨会话的历史薄弱知识点：
    1. 优先从 PostgreSQL 的 HistoryStore 读取最近面试记录；
    2. 与本地 JSON 记忆合并去重，确保无 PG 环境下也能生效。
    """
    collected: List[str] = []
    seen = set()

    if os.getenv("POSTGRESQL_URL"):
        try:
            from app.memory.history_store import HistoryStore

            pg_wps = HistoryStore().get_recent_weak_points(limit_sessions=limit_sessions)
            for wp in pg_wps:
                if wp not in seen:
                    seen.add(wp)
                    collected.append(wp)
        except Exception:
            pass

    for wp in _load_local_weak_points(file_path):
        if wp not in seen:
            seen.add(wp)
            collected.append(wp)

    return collected


def save_session_weak_points(weak_points: List[str], file_path: str = LOCAL_MEMORY_FILE) -> None:
    """持久化本场面试暴露的薄弱知识点到本地长期记忆文件（PostgreSQL 端由 HistoryStore 保存）"""
    try:
        _save_local_weak_points(weak_points, file_path=file_path)
    except Exception:
        pass
