"""
PostgreSQL 持久化存储（面试历史记录）

支持可选的多用户隔离字段 user_id（默认 "default"），并通过
`ALTER TABLE ... ADD COLUMN IF NOT EXISTS` 平滑兼容旧表结构。
"""
import json
import os
from typing import Optional

import psycopg
from dotenv import load_dotenv

from app.logger import get_logger

load_dotenv(override=True)

logger = get_logger(__name__)


class HistoryStore:
    """使用 PostgreSQL 存储面试历史记录"""

    def __init__(self, user_id: str = "default"):
        self.connection_string = os.getenv('POSTGRESQL_URL')
        if not self.connection_string:
            raise ValueError("POSTGRESQL_URL 环境变量未设置")
        self.user_id = user_id or "default"
        self._init_table()

    def _get_conn(self):
        # 限制连接超时，避免 PostgreSQL 不可达时阻塞 CLI / UI 启动
        return psycopg.connect(self.connection_string, connect_timeout=3)

    def _init_table(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS interview_history (
                    id SERIAL PRIMARY KEY,
                    date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    jd TEXT NOT NULL DEFAULT '',
                    jd_summary TEXT NOT NULL DEFAULT '',
                    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
                    weak_points JSONB NOT NULL DEFAULT '[]'::jsonb,
                    user_id TEXT NOT NULL DEFAULT 'default'
                )
            """)
            # 平滑兼容旧表：补充 user_id 列
            conn.execute(
                "ALTER TABLE interview_history "
                "ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'default'"
            )
            conn.commit()

    def load_all(self, user_id: Optional[str] = None) -> list:
        """加载历史记录（默认按当前 user_id 过滤）"""
        uid = user_id or self.user_id
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, date, jd, jd_summary, messages, weak_points "
                "FROM interview_history WHERE user_id = %s ORDER BY id",
                (uid,),
            ).fetchall()
            result = []
            for row in rows:
                date_val = row[1]
                date_str = date_val.strftime("%Y-%m-%d %H:%M") if hasattr(date_val, 'strftime') else str(date_val)
                result.append({
                    "id": row[0],
                    "date": date_str,
                    "jd": row[2],
                    "jd_summary": row[3],
                    "messages": row[4],
                    "weak_points": row[5],
                    "user_id": uid,
                })
            return result

    def append(self, record: dict) -> int:
        """追加一条历史记录，返回数据库生成的 id"""
        uid = record.get("user_id") or self.user_id
        with self._get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO interview_history (date, jd, jd_summary, messages, weak_points, user_id)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    record["date"],
                    record["jd"],
                    record["jd_summary"],
                    json.dumps(record["messages"], ensure_ascii=False),
                    json.dumps(record["weak_points"], ensure_ascii=False),
                    uid,
                ),
            )
            new_id = cursor.fetchone()[0]
            conn.commit()
            return new_id

    def get_recent_weak_points(self, limit_sessions: int = 5, user_id: Optional[str] = None) -> list:
        """获取最近若干场面试记录中的薄弱知识点（去重，按最近优先）"""
        uid = user_id or self.user_id
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT weak_points FROM interview_history WHERE user_id = %s "
                "ORDER BY id DESC LIMIT %s",
                (uid, limit_sessions),
            ).fetchall()

        seen = set()
        result = []
        for (wps,) in rows:
            if not isinstance(wps, list):
                continue
            for wp in wps:
                wp_str = str(wp).strip()
                if wp_str and wp_str not in seen:
                    seen.add(wp_str)
                    result.append(wp_str)
        return result
