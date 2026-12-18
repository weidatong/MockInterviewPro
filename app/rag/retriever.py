"""
检索器封装 (根据 Query 动态检索)
"""
from app.config import COLLECTION_NAME, embedding_model, get_milvus_client


class Retriever:

    def retrieve(self, question: str, limit: int = 5):
        """
        输入用户问题，通过向量化从 Milvus 中找回最相关的 limit 个文本片段
        :param question: 用户问题
        :param limit: 返回数据限制
        :return: 匹配结果列表
        """
        query_vector = embedding_model.embed_query(question)
        milvus_client = get_milvus_client()

        results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vector],
            limit=limit,
            output_fields=['text', 'source'],
        )
        return results[0] if results else []


