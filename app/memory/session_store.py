"""
面试会话元数据管理 (SQLite)

用于记录每个 thread_id 的会话状态（in_progress / finished / aborted），
配合 LangGraph SqliteSaver 实现「继续未完成的面试」断点续传。
"""
import os
import sqlite3
from datetime import datetime
from typing import List, Optional

from app.config import SESSION_DB_PATH
from app.logger import get_logger

logger = get_logger(__name__)


class InterviewSessionStore:
    """轻量会话元数据存储"""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.getenv("SESSION_DB_PATH", SESSION_DB_PATH)
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_table()

    def _connect(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _execute_write(self, sql: str, params: tuple = ()) -> None:
        conn = self._connect()
        try:
            conn.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def _execute_read(self, sql: str, params: tuple = ()):
        conn = self._connect()
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def _init_table(self):
        self._execute_write("""
            CREATE TABLE IF NOT EXISTS interview_sessions (
                thread_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                jd_summary TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'in_progress',
                user_id TEXT NOT NULL DEFAULT 'default'
            )
        """)

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def create_session(self, thread_id: str, jd_summary: str = "", user_id: str = "default") -> None:
        now = self._now()
        self._execute_write(
            """INSERT OR REPLACE INTO interview_sessions
               (thread_id, created_at, updated_at, jd_summary, status, user_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (thread_id, now, now, (jd_summary or "")[:200], "in_progress", user_id or "default"),
        )

    def touch(self, thread_id: str, status: Optional[str] = None) -> None:
        """更新会话活跃时间，可选同步更新状态"""
        now = self._now()
        if status:
            self._execute_write(
                "UPDATE interview_sessions SET updated_at = ?, status = ? WHERE thread_id = ?",
                (now, status, thread_id),
            )
        else:
            self._execute_write(
                "UPDATE interview_sessions SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )

    def update_status(self, thread_id: str, status: str) -> None:
        self.touch(thread_id, status=status)

    def get(self, thread_id: str) -> Optional[dict]:
        rows = self._execute_read(
            "SELECT thread_id, created_at, updated_at, jd_summary, status, user_id "
            "FROM interview_sessions WHERE thread_id = ?",
            (thread_id,),
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "thread_id": row[0],
            "created_at": row[1],
            "updated_at": row[2],
            "jd_summary": row[3],
            "status": row[4],
            "user_id": row[5],
        }

    def list_in_progress(self, limit: int = 5, user_id: Optional[str] = None) -> List[dict]:
        """列出最近未完成的会话（按更新时间倒序）"""
        if user_id:
            rows = self._execute_read(
                "SELECT thread_id, created_at, updated_at, jd_summary, status, user_id "
                "FROM interview_sessions WHERE status = 'in_progress' AND user_id = ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (user_id, limit),
            )
        else:
            rows = self._execute_read(
                "SELECT thread_id, created_at, updated_at, jd_summary, status, user_id "
                "FROM interview_sessions WHERE status = 'in_progress' "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
        return [
            {
                "thread_id": r[0],
                "created_at": r[1],
                "updated_at": r[2],
                "jd_summary": r[3],
                "status": r[4],
                "user_id": r[5],
            }
            for r in rows
        ]
