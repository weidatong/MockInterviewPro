"""
Python 代码执行工具 (子进程沙箱 + 超时保护)

在独立子进程中安全执行候选人提交的 Python 代码，支持超时终止与受限内置函数/模块白名单。
"""
import json
import re
import subprocess
import sys
from typing import Any, Dict

from langchain_core.tools import tool

DEFAULT_TIMEOUT_SECONDS = 5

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

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_mod = name.split(".")[0]
    if root_mod not in ALLOWED_MODULES:
        raise ImportError(f"安全限制：不允许导入模块 '{name}'")
    return __import__(name, globals, locals, fromlist, level)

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
    "type": type,
    "hasattr": hasattr,
    "getattr": getattr,
    "setattr": setattr,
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
stdout_buf = io.StringIO()
stderr_buf = io.StringIO()
old_stdout, old_stderr = sys.stdout, sys.stderr
sys.stdout, sys.stderr = stdout_buf, stderr_buf

res = {"success": False, "stdout": "", "stderr": "", "error": ""}
try:
    exec_globals = {"__builtins__": SAFE_BUILTINS, "__name__": "__main__"}
    exec(code, exec_globals)
    res["success"] = True
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"
    res["stderr"] = traceback.format_exc()
finally:
    sys.stdout, sys.stderr = old_stdout, old_stderr
    res["stdout"] = stdout_buf.getvalue()
    if stderr_buf.getvalue():
        res["stderr"] += stderr_buf.getvalue()

print(json.dumps(res, ensure_ascii=False))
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

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SANDBOX_RUNNER],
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
