"""
复盘报告导出工具单元测试
"""
import unittest
from datetime import datetime

from app.ui.report_export import (
    build_report_filename,
    build_report_markdown,
    extract_review_report,
)


class TestReportExport(unittest.TestCase):
    def test_filename_format(self):
        name = build_report_filename(datetime(2026, 12, 23, 10, 5))
        self.assertEqual(name, "MockInterview_复盘报告_20261223_1005.md")

    def test_extract_review_report_prefers_report_message(self):
        messages = [
            ("user", "我的回答"),
            ("assistant", "问题：请解释 Redis 持久化机制"),
            ("user", "RDB 和 AOF"),
            ("assistant", "## 面试复盘报告\n\n### 量化评分\n| 维度 | 得分 |"),
        ]
        report = extract_review_report(messages)
        self.assertIn("## 面试复盘报告", report)
        self.assertIn("量化评分", report)

    def test_build_markdown_contains_header_and_weak_points(self):
        messages = [
            ("assistant", "## 面试复盘报告\n\n| 维度 | 得分 |\n|---|---|\n| 基础原理 | 7/10 |"),
        ]
        md = build_report_markdown(
            messages,
            jd="Python 后端开发工程师",
            weak_points=["Redis 持久化"],
            date="2026-12-23 10:05",
        )
        self.assertTrue(md.startswith("# MockInterview Pro 面试复盘报告"))
        self.assertIn("Python 后端开发工程师", md)
        self.assertIn("Redis 持久化", md)
        self.assertIn("基础原理 | 7/10", md)

    def test_build_markdown_fallback_without_report(self):
        md = build_report_markdown([("assistant", "普通回复")], jd="JD")
        self.assertIn("普通回复", md)


if __name__ == "__main__":
    unittest.main()
