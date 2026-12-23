"""
统一日志配置 (避免业务代码直接使用 print)
"""
import logging
import sys

_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """初始化项目根 Logger（仅执行一次），统一输出格式到 stderr"""
    global _CONFIGURED
    if _CONFIGURED:
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root_logger = logging.getLogger("mockinterview")
    root_logger.setLevel(level)
    root_logger.addHandler(handler)
    root_logger.propagate = False
    _CONFIGURED = True


def get_logger(name: str = "mockinterview") -> logging.Logger:
    """获取统一格式的项目 Logger"""
    configure_logging()
    if name != "mockinterview" and not name.startswith("mockinterview."):
        name = f"mockinterview.{name}"
    return logging.getLogger(name)
