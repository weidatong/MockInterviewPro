"""
Python 代码执行工具 (AST 静态检查 + 子进程沙箱 + 超时保护)

在独立子进程中安全执行候选人提交的 Python 代码，支持：
- AST 静态安全检查（拦截 dunder 反射属性与 eval/exec/getattr 等危险调用）
- 受限内置函数与模块白名单
- stdout / stderr 输出长度截断
- 隔离模式 (-I) 子进程 + 超时终止
"""
import ast
import json
import re
import subprocess
import sys
from typing import Any, Dict, Optional

from langchain_core.tools import tool

DEFAULT_TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARS = 10000

# 禁止在候选人代码中出现的危险名称
_FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "memoryview",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__package__",
}

# 允许保留的 dunder 名称（常见于 if __name__ == "__main__"）
_ALLOWED_DUNDER_NAMES = {"__name__"}
_ALLOWED_DUNDER_STRINGS = {"__name__", "__main__"}


def validate_code_safety(code: str) -> Optional[str]:
    """
    AST 静态安全检查。
    :return: 违规时返回错误信息（以「安全限制：」开头），安全时返回 None
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # 语法错误交给沙箱统一报 SyntaxError，保持原有错误提示
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__") and attr not in _ALLOWED_DUNDER_NAMES:
                return f"安全限制：禁止访问敏感属性 '{attr}'"
        elif isinstance(node, ast.Name):
            name = node.id
            if name in _FORBIDDEN_NAMES:
                return f"安全限制：禁止使用敏感名称 '{name}'"
            if name.startswith("__") and name.endswith("__") and name not in _ALLOWED_DUNDER_NAMES:
                return f"安全限制：禁止使用敏感名称 '{name}'"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if (
                value.startswith("__")
                and value.endswith("__")
                and value not in _ALLOWED_DUNDER_STRINGS
            ):
                return f"安全限制：禁止使用敏感字符串 '{value}'"

    return None


_SANDBOX_RUNNER = r"""
import io
import json
import sys
import traceback

ALLOWED_MODULES = {
    "math", "collections", "itertools", "heapq", "bisect",
    "functools", "re", "json", "typing", "string", "random",
    "datetime", "copy", "operator", "decimal", "fractions",
}

MAX_OUTPUT_CHARS = 10000


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_mod = name.split(".")[0]
    if root_mod not in ALLOWED_MODULES:
        raise ImportError(f"安全限制：不允许导入模块 '{name}'")
    return __import__(name, globals, locals, fromlist, level)


class _LimitedBuffer:
    # 限制最大捕获长度的输出缓冲区，避免无限 print 撑爆内存

    def __init__(self, limit=MAX_OUTPUT_CHARS):
        self._limit = limit
        self._parts = []
        self._size = 0
        self.truncated = False

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        if self._size >= self._limit:
            self.truncated = True
            return len(s)
        remaining = self._limit - self._size
        if len(s) > remaining:
            s = s[:remaining]
            self.truncated = True
        self._parts.append(s)
        self._size += len(s)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False

    def writable(self):
        return True

    def getvalue(self):
        text = "".join(self._parts)
        if self.truncated:
            text += f"\n...[输出已截断，超过 {self._limit} 字符]"
        return text


SAFE_BUILTINS = {
    "print": print,
    "len": len,
    "range": range,
    "int": int,
    "float": float,
    "str": str,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
    "bool": bool,
    "True": True,
    "False": False,
    "None": None,
    "sorted": sorted,
    "reversed": reversed,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "any": any,
    "all": all,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "pow": pow,
    "divmod": divmod,
    "chr": chr,
    "ord": ord,
    "repr": repr,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "StopIteration": StopIteration,
    "RuntimeError": RuntimeError,
    "AssertionError": AssertionError,
    "__build_class__": __build_class__,
    "object": object,
    "super": super,
    "staticmethod": staticmethod,
    "classmethod": classmethod,
    "property": property,
    "__import__": _safe_import,
}

code = sys.stdin.read()
stdout_buf = _LimitedBuffer(MAX_OUTPUT_CHARS)
stderr_buf = _LimitedBuffer(MAX_OUTPUT_CHARS)
old_stdout, old_stderr = sys.stdout, sys.stderr
sys.stdout, sys.stderr = stdout_buf, stderr_buf

res = {"success": False, "stdout": "", "stderr": "", "error": ""}
try:
    exec_globals = {"__builtins__": SAFE_BUILTINS, "__name__": "__main__"}
    exec(code, exec_globals)
    res["success"] = True
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"
    res["stderr"] = traceback.format_exc()[:4000]
finally:
    sys.stdout, sys.stderr = old_stdout, old_stderr
    res["stdout"] = stdout_buf.getvalue()
    if stderr_buf.getvalue():
        res["stderr"] += stderr_buf.getvalue()

print(json.dumps(res, ensure_ascii=True))
"""


def extract_python_code(text: str) -> str:
    """从包含 Markdown 代码块的文本中提取 Python 代码；若无代码块则原样返回。"""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks if b.strip())
    return text.strip()


@tool
def execute_python_code(code: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """
    在带超时保护的受限子进程沙箱中执行候选人提交的 Python 代码并返回运行结果。
    用于验证算法题、代码片段是否正确。

    Args:
        code: 需要执行的 Python 代码字符串（支持自动去除 Markdown 代码块标记）
        timeout: 最大允许运行秒数，默认 5 秒

    Returns:
        包含 success、stdout、stderr、error 的字典
    """
    cleaned_code = extract_python_code(code)
    if not cleaned_code:
        return {"success": False, "stdout": "", "stderr": "", "error": "未检测到可执行的代码"}

    # 1) AST 静态安全检查（在启动子进程之前拦截）
    safety_error = validate_code_safety(cleaned_code)
    if safety_error:
        return {"success": False, "stdout": "", "stderr": "", "error": safety_error}

    try:
        # 2) 使用 -I 隔离模式启动子进程，避免加载用户目录或当前工作目录的恶意模块
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
            input=cleaned_code,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        output = (proc.stdout or "").strip()
        if output:
            return json.loads(output)
        return {
            "success": False,
            "stdout": "",
            "stderr": proc.stderr or "",
            "error": f"子进程异常退出 (code={proc.returncode})",
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": "",
            "error": f"代码执行超时（超过 {timeout} 秒），可能存在死循环或性能问题。",
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": "",
            "error": f"沙箱执行异常: {type(e).__name__}: {e}",
        }
