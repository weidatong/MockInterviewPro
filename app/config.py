"""
全局配置 (加载 .env，懒加载 LLM、Embeddings 模型实例)

注意：模块导入阶段不初始化任何外部服务，确保离线 / Mock 环境下可安全导入。
"""
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv(override=True)

# ===== 通用环境变量（兼容旧变量名） =====
CHAT_MODEL = os.getenv('CHAT_MODEL', 'deepseek-chat')
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'qwen3-embedding:8b')
EMBEDDING_HOST = os.getenv('EMBEDDING_HOST', 'http://localhost:11434')
MILVUS_URI = os.getenv('MILVUS_URI', 'http://localhost:19530')
DB_NAME = os.getenv('DB_NAME', 'mock_interview_pro')
COLLECTION_NAME = (
    os.getenv('COLLECTION_NAME')
    or os.getenv('COLLECTION_JDS_NAME')
    or 'interview_knowledge_base'
)
CHECKPOINT_DB_PATH = os.getenv('CHECKPOINT_DB_PATH', 'data/interview_checkpoints.db')
SESSION_DB_PATH = os.getenv('SESSION_DB_PATH', 'data/interview_sessions.db')

# 默认面试参数
DEFAULT_NUM_QUESTIONS = int(os.getenv('DEFAULT_NUM_QUESTIONS', '5'))
DEFAULT_DIFFICULTY = os.getenv('DEFAULT_DIFFICULTY', '中级')
DEFAULT_INTERVIEW_STYLE = os.getenv('DEFAULT_INTERVIEW_STYLE', '标准')
DEFAULT_MAX_PROBE_PER_QUESTION = int(os.getenv('DEFAULT_MAX_PROBE_PER_QUESTION', '2'))
DEFAULT_USER_ID = os.getenv('DEFAULT_USER_ID', 'default')

# LLM 调用失败重试次数
LLM_MAX_RETRIES = int(os.getenv('LLM_MAX_RETRIES', '3'))

# ===== 懒加载实例 =====
_raw_llm_instance = None
_llm_instance = None
_embedding_instance = None


def get_raw_llm():
    """延迟获取未包装重试的原始 Chat 模型单例（供 with_structured_output 等底层绑定使用）"""
    global _raw_llm_instance
    if _raw_llm_instance is None:
        from langchain.chat_models import init_chat_model

        _raw_llm_instance = init_chat_model(model=CHAT_MODEL)
    return _raw_llm_instance


def get_llm():
    """延迟获取并初始化 Chat 模型单例（附带网络瞬断重试策略）"""
    global _llm_instance
    if _llm_instance is None:
        model = get_raw_llm()
        if hasattr(model, "with_retry"):
            try:
                model = model.with_retry(stop_after_attempt=LLM_MAX_RETRIES)
            except Exception:
                # 重试包装失败时降级为原始模型，不影响主流程
                pass
        _llm_instance = model
    return _llm_instance


def get_embedding_model():
    """延迟获取并初始化 Embedding 模型单例"""
    global _embedding_instance
    if _embedding_instance is None:
        from langchain_ollama import OllamaEmbeddings

        _embedding_instance = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=EMBEDDING_HOST,
        )
    return _embedding_instance


class _LazyStructuredLLM:
    """延迟绑定 with_structured_output 的代理，避免模块导入时初始化 LLM"""

    def __init__(self, schema, kwargs: Optional[dict] = None):
        self._schema = schema
        self._kwargs = kwargs or {}
        self._bound = None

    def _get_bound(self):
        if self._bound is None:
            # 必须先对原始 BaseChatModel 调用 with_structured_output，
            # 再包装 with_retry（RunnableRetry 本身不具备 with_structured_output 方法）
            bound = get_raw_llm().with_structured_output(self._schema, **self._kwargs)
            if hasattr(bound, "with_retry"):
                try:
                    bound = bound.with_retry(stop_after_attempt=LLM_MAX_RETRIES)
                except Exception:
                    pass
            self._bound = bound
        return self._bound

    def invoke(self, *args, **kwargs):
        return self._get_bound().invoke(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self._get_bound(), item)


class _LazyLLMProxy:
    """模块级 llm 兼容代理：属性访问时按需初始化真实模型"""

    def with_structured_output(self, schema, **kwargs):
        return _LazyStructuredLLM(schema, kwargs)

    def __getattr__(self, item):
        return getattr(get_llm(), item)


class _LazyEmbeddingProxy:
    """模块级 embedding_model 兼容代理：按需初始化真实 Embedding 模型"""

    def embed_documents(self, texts):
        return get_embedding_model().embed_documents(texts)

    def embed_query(self, text):
        return get_embedding_model().embed_query(text)

    def __getattr__(self, item):
        return getattr(get_embedding_model(), item)


# 兼容层：既有代码可继续 `from app.config import llm, embedding_model`
llm = _LazyLLMProxy()
embedding_model = _LazyEmbeddingProxy()

# ===== Milvus 向量数据库（延迟初始化，避免未启动 Milvus 时导入即崩溃） =====
_milvus_client = None


def get_milvus_client():
    """延迟获取并初始化 MilvusClient 单例"""
    global _milvus_client
    if _milvus_client is None:
        from pymilvus import MilvusClient

        client = MilvusClient(uri=MILVUS_URI)
        existing_databases = client.list_databases()
        if DB_NAME not in existing_databases:
            client.create_database(DB_NAME)
        client.use_database(db_name=DB_NAME)
        _milvus_client = client
    return _milvus_client


def get_tavily_api_key() -> Optional[str]:
    """获取 Tavily API Key（同时兼容 TAVILY_API_KEY 与历史 TAIL_API_KEY）"""
    return os.getenv('TAVILY_API_KEY') or os.getenv('TAIL_API_KEY')
