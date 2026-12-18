"""
文档加载、切分、向量化入库逻辑
"""
import os
from typing import Optional

from langchain_community.document_loaders import (
    TextLoader,
    PDFPlumberLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import COLLECTION_NAME, embedding_model, get_milvus_client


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
        self.milvus_client = get_milvus_client()

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
        dimension = int(os.getenv("COLLECTION_DIMENSION", "4096"))
        if not self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.create_collection(
                self.collection_name,
                dimension=dimension,
                metric_type='COSINE',
                auto_id=True,
            )

    # 自动选择 loader
    def load_single_file(self, file_path: str):
        ext = file_path.lower().split(".")[-1]

        if ext == "txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == "md":
            loader = UnstructuredMarkdownLoader(file_path)
        elif ext == "pdf":
            loader = PDFPlumberLoader(file_path)
        elif ext in ("doc", "docx"):
            loader = UnstructuredWordDocumentLoader(file_path)
        else:
            print(f"Unsupported file type: {file_path}")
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
        chunks = self.splitter.split_documents([doc])
        if not chunks:
            return []
        vectors = embedding_model.embed_documents(
            [chunk.page_content for chunk in chunks]
        )

        return [
            {
                "vector": vectors[i],
                "text": chunks[i].page_content,
                "source": chunks[i].metadata.get("source", "unknown"),
            }
            for i in range(len(vectors))
        ]

    def insert_to_milvus(self, rows):
        if not rows:
            return
        self.milvus_client.insert(collection_name=self.collection_name, data=rows)
        self.milvus_client.flush(collection_name=self.collection_name)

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

        print(f"Inserted {total} rows into {self.collection_name}.")
        return total


if __name__ == "__main__":
    ingestor = RAGIngestor(data_dir="data", collection_name=COLLECTION_NAME)
    ingestor.run()















