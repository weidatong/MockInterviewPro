"""
PostgreSQL 持久化存储（面试历史记录）
"""
import json
import os

import psycopg
from dotenv import load_dotenv

load_dotenv(override=True)


class HistoryStore:
    """使用 PostgreSQL 存储面试历史记录"""

    def __init__(self):
        self.connection_string = os.getenv('POSTGRESQL_URL')
        if not self.connection_string:
            raise ValueError("POSTGRESQL_URL 环境变量未设置")
        self._init_table()

    def _get_conn(self):
        return psycopg.connect(self.connection_string)

    def _init_table(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS interview_history (
                    id SERIAL PRIMARY KEY,
                    date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    jd TEXT NOT NULL DEFAULT '',
                    jd_summary TEXT NOT NULL DEFAULT '',
                    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
                    weak_points JSONB NOT NULL DEFAULT '[]'::jsonb
                )
            """)
            conn.commit()

    def load_all(self) -> list:
        """加载所有历史记录"""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, date, jd, jd_summary, messages, weak_points "
                "FROM interview_history ORDER BY id"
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
                })
            return result

    def append(self, record: dict) -> int:
        """追加一条历史记录，返回数据库生成的 id"""
        with self._get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO interview_history (date, jd, jd_summary, messages, weak_points)
                   VALUES (%s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    record["date"],
                    record["jd"],
                    record["jd_summary"],
                    json.dumps(record["messages"], ensure_ascii=False),
                    json.dumps(record["weak_points"], ensure_ascii=False),
                ),
            )
            new_id = cursor.fetchone()[0]
            conn.commit()
            return new_id

    def get_recent_weak_points(self, limit_sessions: int = 5) -> list:
        """获取最近若干场面试记录中的薄弱知识点（去重，按最近优先）"""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT weak_points FROM interview_history ORDER BY id DESC LIMIT %s",
                (limit_sessions,),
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
