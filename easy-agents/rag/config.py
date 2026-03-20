"""
RAG管道配置类
存储管道的可配置参数
"""

from typing import Dict, Any


class RagPipelineConfig:
    """
    RAG管道配置类，存储管道的可配置参数
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        embedding_dim: int = 384,
        similarity_threshold: float = 0.5,
        max_chunks_per_doc: int = 100,
        top_k: int = 5,
        batch_size: int = 64,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: str = None,
        qdrant_collection_name: str = "hello_agents_rag_vectors",
        qdrant_vector_size: int = 1024,
        rag_namespace: str = "default",
        only_rag_data: bool = True,
        score_threshold: float = None,
        cache_db: str = None,
        ocr_languages: str = "eng+chi_sim",
        **kwargs
    ):
        """
        初始化管道配置
        
        Args:
            chunk_size: 分块大小
            chunk_overlap: 分块重叠大小
            embedding_dim: 嵌入向量维度
            similarity_threshold: 相似度阈值
            max_chunks_per_doc: 每个文档最大分块数
            top_k: 检索返回的文档数量
            batch_size: 批处理大小
            qdrant_url: Qdrant服务URL
            qdrant_api_key: Qdrant服务API密钥
            qdrant_collection_name: Qdrant集合名称
            qdrant_vector_size: Qdrant向量维度
            rag_namespace: RAG命名空间
            only_rag_data: 是否只检索RAG数据
            score_threshold: 分数阈值
            cache_db: 缓存数据库路径
            ocr_languages: OCR语言设置
            **kwargs: 其他配置参数
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold
        self.max_chunks_per_doc = max_chunks_per_doc
        self.top_k = top_k
        self.batch_size = batch_size
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.qdrant_collection_name = qdrant_collection_name
        self.qdrant_vector_size = qdrant_vector_size
        self.rag_namespace = rag_namespace
        self.only_rag_data = only_rag_data
        self.score_threshold = score_threshold
        self.cache_db = cache_db
        self.ocr_languages = ocr_languages
        self.extra_config = kwargs