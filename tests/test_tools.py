"""
工具调用单元测试：代码沙箱执行与联网搜索
"""
import unittest
from unittest.mock import MagicMock, patch

from app.tools.code_executor import execute_python_code, extract_python_code
from app.tools.web_search import search_from_web


class TestCodeExecutor(unittest.TestCase):
    def test_extract_python_code_from_markdown(self):
        raw = "这是我的快速排序实现：\n```python\ndef add(a, b):\n    return a + b\nprint(add(2, 3))\n```\n时间复杂度 O(n log n)"
        extracted = extract_python_code(raw)
        self.assertIn("def add(a, b):", extracted)
        self.assertNotIn("这是我的快速排序实现", extracted)

    def test_execute_valid_python_code(self):
        code = "```python\ndef fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\nprint(fib(6))\n```"
        res = execute_python_code.invoke({"code": code})
        self.assertTrue(res["success"])
        self.assertEqual(res["stdout"].strip(), "8")
        self.assertEqual(res["error"], "")

    def test_execute_syntax_error(self):
        res = execute_python_code.invoke({"code": "def broken(:"})
        self.assertFalse(res["success"])
        self.assertIn("SyntaxError", res["error"])

    def test_execute_timeout_kills_infinite_loop(self):
        res = execute_python_code.invoke({"code": "while True:\n    pass", "timeout": 1})
        self.assertFalse(res["success"])
        self.assertIn("超时", res["error"])

    def test_execute_blocks_dangerous_import(self):
        res = execute_python_code.invoke({"code": "import os\nprint(os.listdir('.'))"})
        self.assertFalse(res["success"])
        self.assertIn("安全限制", res["error"])

    def test_execute_allows_safe_stdlib_import(self):
        res = execute_python_code.invoke({"code": "import math\nprint(math.gcd(12, 18))"})
        self.assertTrue(res["success"])
        self.assertEqual(res["stdout"].strip(), "6")

    def test_blocks_subclass_reflection(self):
        """T04：必须拦截通过对象模型反射绕过沙箱"""
        res = execute_python_code.invoke({"code": "print(().__class__.__base__.__subclasses__())"})
        self.assertFalse(res["success"])
        self.assertIn("安全限制", res["error"])

    def test_blocks_getattr_builtins_import(self):
        """T04：必须拦截 getattr(__builtins__, '__import__') 逃逸"""
        res = execute_python_code.invoke({"code": 'getattr(__builtins__, "__import__")("os")'})
        self.assertFalse(res["success"])
        self.assertIn("安全限制", res["error"])

    def test_blocks_dunder_import_string(self):
        """T04：拦截通过字符串访问 dunder 属性的反射写法"""
        res = execute_python_code.invoke({"code": 'x = getattr(object, "__class__")\nprint(x)'})
        self.assertFalse(res["success"])
        self.assertIn("安全限制", res["error"])

    def test_allows_class_recursion_and_whitelisted_stdlib(self):
        """T04：正常算法代码（类定义、递归、collections/heapq/math）应正常通过"""
        code = (
            "import math\n"
            "import heapq\n"
            "from collections import deque\n"
            "class Solver:\n"
            "    def fact(self, n):\n"
            "        return 1 if n <= 1 else n * self.fact(n - 1)\n"
            "print(Solver().fact(5), math.gcd(12, 18), heapq.nsmallest(2, [3, 1, 2]), list(deque([1, 2])))\n"
        )
        res = execute_python_code.invoke({"code": code})
        self.assertTrue(res["success"], res.get("error"))
        self.assertEqual(res["stdout"].strip(), "120 6 [1, 2] [1, 2]")

    def test_stdout_is_truncated(self):
        """T04：限制 stdout 最大捕获长度，避免无限输出撑爆内存"""
        res = execute_python_code.invoke({"code": "print('a' * 20000)"})
        self.assertTrue(res["success"])
        self.assertLessEqual(len(res["stdout"]), 10200)
        self.assertIn("截断", res["stdout"])


class TestWebSearch(unittest.TestCase):
    @patch("app.tools.web_search.get_tavily_api_key", return_value=None)
    def test_missing_api_key_returns_error(self, _mock_key):
        res = search_from_web.invoke("Redis 7.4 new features")
        self.assertIsInstance(res, dict)
        self.assertIn("error", res)

    @patch("app.tools.web_search.TavilyClient")
    @patch("app.tools.web_search.get_tavily_api_key", return_value="tvly-test-key")
    def test_search_from_web_calls_tavily(self, _mock_key, mock_client_cls):
        mock_instance = MagicMock()
        mock_instance.search.return_value = {"results": [{"title": "Redis Docs", "content": "RDB and AOF"}]}
        mock_client_cls.return_value = mock_instance

        res = search_from_web.invoke("Redis persistence")
        mock_client_cls.assert_called_once_with(api_key="tvly-test-key")
        mock_instance.search.assert_called_once_with("Redis persistence", max_results=5)
        self.assertEqual(res["results"][0]["title"], "Redis Docs")


if __name__ == "__main__":
    unittest.main()
