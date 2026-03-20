"""
RAG (Retrieval Augmented Generation) 系统管理器
实现用户层统一接口，协调应用层、处理层、存储层和基础层的功能
"""

from typing import Dict, Any, List, Optional, Sequence
from enum import Enum
from .document import Document
from .interfaces import IRagProcessor, IRagRetriever, IRagStorage
from .config import RagPipelineConfig


class RagPipelineStatus(Enum):
    """
    RAG Pipeline状态枚举
    """
    CREATED = "created"
    PROCESSING = "processing"
    READY = "ready"
    ERROR = "error"


class RagManager:
    """
    RAG系统管理器，负责与用户或Agent的交互逻辑
    协调应用层、处理层、存储层和基础层的功能
    """
    
    def __init__(self, llm_client=None):
        """
        初始化RAG管理器
        
        Args:
            llm_client: LLM客户端实例
        """
        self._pipelines: Dict[str, Dict[str, Any]] = {}
        self.llm = llm_client
        self.processor: Optional[IRagProcessor] = None
        self.retriever: Optional[IRagRetriever] = None
        self.storage: Optional[IRagStorage] = None
    
    def create_pipeline(
        self, 
        pipeline_id: str, 
        config: RagPipelineConfig,
        processor: IRagProcessor,
        retriever: IRagRetriever,
        storage: IRagStorage
    ) -> bool:
        """
        创建一个新的RAG管道
        
        Args:
            pipeline_id: 管道ID
            config: 管道配置
            processor: 文档处理器
            retriever: 检索器
            storage: 存储接口
            
        Returns:
            是否创建成功
        """
        try:
            # 检查pipeline_id是否已存在
            if pipeline_id in self._pipelines:
                print(f"Pipeline with ID {pipeline_id} already exists.")
                return False
            
            # 创建管道实例，包含配置、状态和组件
            pipeline = {
                "config": config,
                "processor": processor,
                "retriever": retriever,
                "storage": storage,
                "status": RagPipelineStatus.CREATED
            }
            
            # 将管道添加到管理器中
            self._pipelines[pipeline_id] = pipeline
            
            # 可以在这里初始化管道，例如创建必要的集合或资源
            # 目前只是设置为CREATED状态，后续可以通过其他方法更新状态
            
            return True
        except Exception as e:
            print(f"Error creating pipeline {pipeline_id}: {str(e)}")
            return False
    
    def update_pipeline_config(self, pipeline_id: str, config: RagPipelineConfig) -> bool:
        """
        更新管道配置
        
        Args:
            pipeline_id: 管道ID
            config: 新的配置
            
        Returns:
            是否更新成功
        """
        pass
    
    def delete_pipeline(self, pipeline_id: str) -> bool:
        """
        删除指定的RAG管道
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            是否删除成功
        """
        pass
    
    def add_documents(self, pipeline_id: str, file_paths: Sequence[str]) -> bool:
        """
        向指定管道添加文档
        
        Args:
            pipeline_id: 管道ID
            file_paths: 要添加的文件路径序列
            
        Returns:
            是否添加成功
        """
        try:
            # 检查管道是否存在
            if pipeline_id not in self._pipelines:
                print(f"Pipeline with ID {pipeline_id} does not exist.")
                return False
            
            # 获取管道配置和组件
            pipeline = self._pipelines[pipeline_id]
            config = pipeline["config"]
            processor = pipeline["processor"]
            storage = pipeline["storage"]
            
            # 更新管道状态为PROCESSING
            pipeline["status"] = RagPipelineStatus.PROCESSING
            
            # 使用处理器加载并分块文档
            chunks = processor.load_and_chunk_texts(
                paths=file_paths,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                namespace=getattr(config, 'rag_namespace', 'default'),
                source_label="rag"
            )
            
            # 使用存储接口对块进行索引
            storage.index_chunks(
                store=None,  # 使用默认向量存储
                chunks=chunks,
                cache_db=getattr(config, 'cache_db', None),
                batch_size=getattr(config, 'batch_size', 64),
                rag_namespace=getattr(config, 'rag_namespace', 'default')
            )
            
            # 更新管道状态为READY
            pipeline["status"] = RagPipelineStatus.READY
            
            return True
        except Exception as e:
            print(f"Error adding documents to pipeline {pipeline_id}: {str(e)}")
            # 更新管道状态为ERROR
            if pipeline_id in self._pipelines:
                self._pipelines[pipeline_id]["status"] = RagPipelineStatus.ERROR
            return False
    
    def query(
        self, 
        pipeline_id: str, 
        query_text: str, 
        top_k: int = 5,
        custom_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        查询指定管道
        
        Args:
            pipeline_id: 管道ID
            query_text: 查询文本
            top_k: 返回结果数量
            custom_params: 自定义参数
            
        Returns:
            查询结果字典，包含context, sources, answer等字段
        """
        try:
            # 检查管道是否存在
            if pipeline_id not in self._pipelines:
                print(f"Pipeline with ID {pipeline_id} does not exist.")
                return {"error": f"Pipeline {pipeline_id} not found", "context": [], "sources": [], "answer": ""}
            
            # 检查管道状态是否为READY
            pipeline = self._pipelines[pipeline_id]
            if pipeline["status"] != RagPipelineStatus.READY:
                print(f"Pipeline with ID {pipeline_id} is not ready for querying. Current status: {pipeline['status']}")
                return {"error": f"Pipeline {pipeline_id} is not ready", "context": [], "sources": [], "answer": ""}
            
            # 获取管道配置和组件
            config = pipeline["config"]
            retriever = pipeline["retriever"]
            
            # 使用自定义参数或配置中的默认值
            actual_top_k = custom_params.get("top_k", top_k) if custom_params else top_k
            score_threshold = custom_params.get("score_threshold", None) if custom_params else None
            
            # 通过检索器进行搜索
            search_results = retriever.search_vectors(
                store=None,  # 使用默认向量存储
                query=query_text,
                top_k=actual_top_k,
                rag_namespace=getattr(config, 'rag_namespace', 'default'),
                only_rag_data=getattr(config, 'only_rag_data', True),
                score_threshold=score_threshold
            )
            
            # 处理搜索结果
            context = []
            sources = []
            for result in search_results:
                content = result.get("content", "")
                metadata = result.get("metadata", {})
                
                context.append(content)
                sources.append({
                    "id": result.get("id"),
                    "metadata": metadata,
                    "similarity_score": result.get("similarity_score", 0)
                })
            
            # 返回查询结果
            return {
                "context": context,
                "sources": sources,
                "answer": ""  # 答案将在generate_answer方法中生成
            }
        except Exception as e:
            print(f"Error querying pipeline {pipeline_id}: {str(e)}")
            return {"error": str(e), "context": [], "sources": [], "answer": ""}
    
    def batch_query(
        self, 
        pipeline_id: str, 
        queries: List[str], 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        批量查询
        
        Args:
            pipeline_id: 管道ID
            queries: 查询文本列表
            top_k: 返回结果数量
            
        Returns:
            查询结果列表
        """
        pass
    
    def get_pipeline_status(self, pipeline_id: str) -> RagPipelineStatus:
        """
        获取管道状态
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            管道状态枚举
        """
        return self._pipelines[pipeline_id]["status"]
    
    def generate_answer(self, query: str, context: List[Document]) -> str:
        """
        基于上下文生成答案
        
        Args:
            query: 查询文本
            context: 上下文文档列表
            
        Returns:
            生成的答案
        """
        pass
    
    def rerank_results(
        self, 
        query: str, 
        documents: List[Document], 
        method: str = "similarity"
    ) -> List[Document]:
        """
        对检索结果进行重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            method: 重排序方法
            
        Returns:
            重排序后的文档列表
        """
        pass
    
    def evaluate_pipeline(
        self, 
        pipeline_id: str, 
        test_queries: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        评估管道性能
        
        Args:
            pipeline_id: 管道ID
            test_queries: 测试查询列表，包含query和expected_answers
            
        Returns:
            性能指标字典
        """
        pass
    
    def get_stats(self, pipeline_id: str) -> Dict[str, Any]:
        """
        获取管道统计信息
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            包含统计信息的字典
        """
        try:
            # 检查管道是否存在
            if pipeline_id not in self._pipelines:
                print(f"Pipeline with ID {pipeline_id} does not exist.")
                return {"error": f"Pipeline {pipeline_id} not found", "stats": {}}
            
            # 获取管道组件
            pipeline = self._pipelines[pipeline_id]
            storage = pipeline["storage"]
            config = pipeline["config"]
            
            # 尝试获取集合统计信息
            # 注意：IRagStorage接口目前没有定义get_collection_stats方法
            # 因此我们返回管道的配置和状态信息作为统计信息
            stats = {
                "pipeline_id": pipeline_id,
                "status": pipeline["status"].value,
                "config": {
                    "chunk_size": config.chunk_size,
                    "chunk_overlap": config.chunk_overlap,
                    "embedding_dim": config.embedding_dim,
                    "similarity_threshold": config.similarity_threshold,
                    "max_chunks_per_doc": config.max_chunks_per_doc,
                    "top_k": getattr(config, 'top_k', 5),
                    "batch_size": getattr(config, 'batch_size', 64),
                    "rag_namespace": getattr(config, 'rag_namespace', 'default'),
                    "only_rag_data": getattr(config, 'only_rag_data', True)
                },
                "components": {
                    "processor_type": type(pipeline["processor"]).__name__,
                    "retriever_type": type(pipeline["retriever"]).__name__,
                    "storage_type": type(storage).__name__
                }
            }
            stats["collection_stats"] = storage.store.get_collection_stats()
            return stats

        except Exception as e:
            print(f"获取管道统计信息时出错 {pipeline_id}: {str(e)}")
            return {"error": str(e), "stats": {}}
