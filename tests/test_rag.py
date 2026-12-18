"""
RAG 知识库入库与检索单元测试（Mock Milvus 与 Embedding）
"""
import unittest
from unittest.mock import MagicMock, patch

from app.rag.ingest import RAGIngestor
from app.rag.retriever import Retriever


class TestRAGPipeline(unittest.TestCase):
    @patch("app.rag.ingest.embedding_model")
    @patch("app.rag.ingest.get_milvus_client")
    def test_ingest_text_splits_and_inserts(self, mock_get_client, mock_embed):
        mock_client = MagicMock()
        mock_client.has_collection.return_value = False
        mock_get_client.return_value = mock_client
        mock_embed.embed_documents.side_effect = lambda texts: [[0.1] * 4 for _ in texts]

        ingestor = RAGIngestor(data_dir="data", collection_name="test_kb", chunk_size=50, chunk_overlap=10)
        mock_client.create_collection.assert_called_once()

        sample_text = "Redis 支持 RDB 和 AOF 两种持久化方式。" * 10
        count = ingestor.ingest_text(sample_text, source="redis_notes.md")

        self.assertGreater(count, 1)
        mock_client.insert.assert_called_once()
        mock_client.flush.assert_called_once_with(collection_name="test_kb")

    @patch("app.rag.retriever.embedding_model")
    @patch("app.rag.retriever.get_milvus_client")
    def test_retriever_returns_top_matches(self, mock_get_client, mock_embed):
        mock_embed.embed_query.return_value = [0.2] * 4
        mock_client = MagicMock()
        mock_client.search.return_value = [[
            {"entity": {"text": "InnoDB 使用 B+ 树索引", "source": "mysql.md"}, "distance": 0.92}
        ]]
        mock_get_client.return_value = mock_client

        retriever = Retriever()
        results = retriever.retrieve("MySQL 索引数据结构", limit=3)

        self.assertEqual(len(results), 1)
        self.assertIn("B+ 树", results[0]["entity"]["text"])
        mock_client.search.assert_called_once()


if __name__ == "__main__":
    unittest.main()
