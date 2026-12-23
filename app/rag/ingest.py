"""
文档加载、切分、向量化入库逻辑
"""
import hashlib
import os
from typing import Optional, Set

from langchain_community.document_loaders import (
    TextLoader,
    PDFPlumberLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import COLLECTION_NAME, embedding_model, get_milvus_client
from app.logger import get_logger

logger = get_logger(__name__)


def compute_text_hash(text: str) -> str:
    """计算分片内容的 SHA-256 指纹，用于入库去重"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


class RAGIngestor:
    def __init__(
        self,
        data_dir: str = "data",
        collection_name: Optional[str] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):
        self.data_dir = data_dir
        self.collection_name = collection_name or COLLECTION_NAME
        self.milvus_client = None

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
        dimension = int(os.getenv("COLLECTION_DIMENSION", "4096"))

        # 已入库分片指纹集合（首次使用时从 Milvus 回填，避免重复点击同步产生重复分片）
        self._seen_hashes: Set[str] = set()
        self._hashes_loaded = False

        # Milvus 不可用时允许先完成本地加载（例如仅解析文档），真正入库时再重试连接
        try:
            self.milvus_client = get_milvus_client()
            if not self.milvus_client.has_collection(self.collection_name):
                self.milvus_client.create_collection(
                    self.collection_name,
                    dimension=dimension,
                    metric_type='COSINE',
                    auto_id=True,
                )
        except Exception as e:
            logger.warning("Milvus 初始化失败，将在实际入库时重试连接: %s", e)

    def _ensure_milvus_client(self):
        """确保 Milvus 客户端可用（延迟重连）"""
        if self.milvus_client is None:
            self.milvus_client = get_milvus_client()
        return self.milvus_client

    def _load_existing_hashes(self) -> None:
        """从 Milvus 集合中回填已入库分片指纹（失败时静默降级为内存去重）"""
        if self._hashes_loaded:
            return
        self._hashes_loaded = True
        if self.milvus_client is None:
            return
        try:
            rows = self.milvus_client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["text_hash"],
                limit=16384,
            )
            for row in rows or []:
                if isinstance(row, dict):
                    h = row.get("text_hash")
                    if isinstance(h, str) and h:
                        self._seen_hashes.add(h)
        except Exception as e:
            logger.debug("回填已入库分片指纹失败（将仅做内存去重）: %s", e)

    # 自动选择 loader
    def load_single_file(self, file_path: str):
        ext = file_path.lower().split(".")[-1]

        if ext in ("txt", "md"):
            # Markdown 直接按 UTF-8 纯文本加载，避免依赖重量级的 unstructured
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == "pdf":
            loader = PDFPlumberLoader(file_path)
        elif ext in ("doc", "docx"):
            try:
                from langchain_community.document_loaders import UnstructuredWordDocumentLoader
            except ImportError as e:
                logger.error(
                    "加载 %s 失败：未安装 unstructured 依赖（可执行 pip install unstructured python-docx 后重试）: %s",
                    file_path,
                    e,
                )
                return []
            try:
                loader = UnstructuredWordDocumentLoader(file_path)
                return loader.load()
            except ImportError as e:
                logger.error(
                    "加载 %s 失败：解析 Word 文档缺少依赖（请安装 unstructured / python-docx）: %s",
                    file_path,
                    e,
                )
                return []
        else:
            logger.warning("Unsupported file type: %s", file_path)
            return []

        return loader.load()

    # 加载目录下所有文件
    def load_docs(self):
        docs = []
        for root, _, files in os.walk(self.data_dir):
            for f in files:
                file_path = os.path.join(root, f)
                docs.extend(self.load_single_file(file_path))
        return docs

    # 分割单个文档
    def process_single_doc(self, doc: Document):
        self._load_existing_hashes()
        chunks = self.splitter.split_documents([doc])
        if not chunks:
            return []

        # 内容去重：过滤已入库指纹与本批次内重复分片
        batch_seen: Set[str] = set()
        unique_chunks = []
        for chunk in chunks:
            text = chunk.page_content or ""
            text_hash = compute_text_hash(text)
            if text_hash in self._seen_hashes or text_hash in batch_seen:
                continue
            batch_seen.add(text_hash)
            unique_chunks.append((chunk, text_hash))

        if not unique_chunks:
            return []

        vectors = embedding_model.embed_documents(
            [chunk.page_content for chunk, _ in unique_chunks]
        )

        return [
            {
                "vector": vectors[i],
                "text": unique_chunks[i][0].page_content,
                "source": unique_chunks[i][0].metadata.get("source", "unknown"),
                "text_hash": unique_chunks[i][1],
            }
            for i in range(len(vectors))
        ]

    def insert_to_milvus(self, rows):
        if not rows:
            return
        client = self._ensure_milvus_client()
        client.insert(collection_name=self.collection_name, data=rows)
        client.flush(collection_name=self.collection_name)
        for row in rows:
            text_hash = row.get("text_hash")
            if text_hash:
                self._seen_hashes.add(text_hash)

    def ingest_text(self, text: str, source: str = "uploaded_doc") -> int:
        """将纯文本直接切分向量化并写入 Milvus，返回入库分片数（供 UI 上传触发）"""
        if not text or not text.strip():
            return 0
        doc = Document(page_content=text.strip(), metadata={"source": source})
        rows = self.process_single_doc(doc)
        self.insert_to_milvus(rows)
        return len(rows)

    def run(self):
        docs = self.load_docs()
        total = 0

        for doc in docs:
            rows = self.process_single_doc(doc)
            self.insert_to_milvus(rows)
            total += len(rows)

        logger.info("Inserted %s rows into %s.", total, self.collection_name)
        return total


if __name__ == "__main__":
    ingestor = RAGIngestor(data_dir="data", collection_name=COLLECTION_NAME)
    ingestor.run()
