"""
全局配置 (加载 .env，初始化 LLM、Embeddings 模型实例)
"""
import os
from typing import Optional
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_ollama import OllamaEmbeddings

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

# ===== LLM 实例 =====
llm = init_chat_model(model=CHAT_MODEL)

# ===== Embedding 模型 =====
embedding_model = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=EMBEDDING_HOST,
)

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
