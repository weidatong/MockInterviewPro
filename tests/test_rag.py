"""
RAG 知识库入库与检索单元测试（Mock Milvus 与 Embedding）
"""
import unittest
from unittest.mock import MagicMock, patch

from app.rag.ingest import RAGIngestor
from app.rag.retriever import Retriever
from app.tools.rag_search import format_retrieval_results, rag_search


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

    def test_ingest_text_deduplicates_repeated_content(self):
        """T03：重复入库相同内容时不应产生重复分片"""
        with patch("app.rag.ingest.embedding_model") as mock_embed, \
                patch("app.rag.ingest.get_milvus_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.has_collection.return_value = True
            mock_client.query.return_value = []
            mock_get_client.return_value = mock_client
            mock_embed.embed_documents.side_effect = lambda texts: [[0.1] * 4 for _ in texts]

            ingestor = RAGIngestor(data_dir="data", collection_name="test_dedup", chunk_size=50, chunk_overlap=10)
            sample_text = "Redis 支持 RDB 和 AOF 两种持久化方式。" * 10

            first = ingestor.ingest_text(sample_text, source="redis.md")
            second = ingestor.ingest_text(sample_text, source="redis.md")

            self.assertGreater(first, 0)
            self.assertEqual(second, 0)
            self.assertEqual(mock_client.insert.call_count, 1)

    def test_format_retrieval_results_filters_and_formats(self):
        results = [
            {"entity": {"text": "InnoDB 使用 B+ 树索引", "source": "mysql.md"}, "distance": 0.92},
            {"entity": {"text": "   ", "source": "empty.md"}, "distance": 0.5},
            {"entity": {"text": "Redis 支持 AOF 重写", "source": "redis.md"}, "distance": 0.88},
        ]
        text = format_retrieval_results(results)
        self.assertIn("InnoDB 使用 B+ 树索引", text)
        self.assertIn("Redis 支持 AOF 重写", text)
        self.assertIn("来源: mysql.md", text)
        self.assertNotIn("entity", text)
        self.assertNotIn("empty.md", text)
        self.assertEqual(format_retrieval_results([]), "")

    @patch("app.tools.rag_search.Retriever")
    def test_rag_search_tool_returns_clean_string(self, mock_retriever_cls):
        """T03：rag_search.invoke 必须返回干净字符串，而非原始字典字符串"""
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"entity": {"text": "InnoDB 使用 B+ 树索引", "source": "mysql.md"}, "distance": 0.92}
        ]
        mock_retriever_cls.return_value = mock_retriever

        result = rag_search.invoke("MySQL 索引")

        self.assertIsInstance(result, str)
        self.assertIn("InnoDB 使用 B+ 树索引", result)
        self.assertIn("mysql.md", result)
        self.assertNotIn("{'id'", result)
        self.assertNotIn("'entity'", result)

    def test_load_markdown_file_without_unstructured(self):
        """T03：.md 文件加载不依赖 unstructured"""
        with patch("app.rag.ingest.get_milvus_client", side_effect=RuntimeError("milvus offline")):
            ingestor = RAGIngestor()
        docs = ingestor.load_single_file("data/interviews/Python后端核心面经.md")
        self.assertGreater(len(docs), 0)
        self.assertIn("Python", docs[0].page_content)


if __name__ == "__main__":
    unittest.main()
