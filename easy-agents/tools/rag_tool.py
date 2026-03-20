from typing import Dict, Any, List
from rag.manager import RagManager
from rag.document import Document
from rag.config import RagPipelineConfig
from rag.interfaces import IRagProcessor, IRagRetriever, IRagStorage
from .base import Tool, tool_action
try:
    from .tool_executor import ToolExecutor
except ImportError:
    from tool_executor import ToolExecutor


class RagTool(Tool):
    """
    RAG工具类，提供RAG系统的各种功能
    """
    
    def __init__(self, rag_manager: RagManager):
        """
        初始化RAG工具
        
        Args:
            rag_manager: RAG管理器实例
        """
        super().__init__(
            name="rag_tool", 
            description="RAG系统工具，支持文档查询、添加、管道创建和状态统计", 
            expandable=True
        )
        self.rag_manager = rag_manager

    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行工具的默认操作
        
        Args:
            parameters: 参数字典
            
        Returns:
            操作结果
        """
        action = parameters.get("action")
        if not action:
            return "错误：必须指定action参数"
        
        if action == "query":
            pipeline_id = parameters.get("pipeline_id")
            query_text = parameters.get("query_text")
            top_k = parameters.get("top_k", 5)
            return self._query_rag(pipeline_id, query_text, top_k)
        elif action == "add_documents":
            pipeline_id = parameters.get("pipeline_id")
            file_paths = parameters.get("file_paths", [])
            return self._add_documents(pipeline_id, file_paths)
        elif action == "get_stats":
            pipeline_id = parameters.get("pipeline_id")
            return self._get_stats(pipeline_id)
        else:
            return f"错误：不支持的操作 '{action}'"
    
    def get_parameters(self) -> List:
        """
        获取工具参数定义
        """
        return []

    @tool_action("rag_query", "执行RAG查询")
    def _query_rag(self, pipeline_id: str, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        执行RAG查询
        
        Args:
            pipeline_id: 管道ID
            query_text: 查询文本
            top_k: 返回结果数量
            
        Returns:
            查询结果字典
        """
        return self.rag_manager.query(pipeline_id, query_text, top_k)

    @tool_action("rag_add_documents", "添加文档到RAG系统")
    def _add_documents(self, pipeline_id: str, file_paths: List[str]) -> bool:
        """
        添加文档到RAG系统
        
        Args:
            pipeline_id: 管道ID
            file_paths: 文件路径列表
            
        Returns:
            是否添加成功
        """
        return self.rag_manager.add_documents(pipeline_id, file_paths)

    @tool_action("rag_create_pipeline", "创建RAG管道")
    def _create_pipeline(
        self, 
        pipeline_id: str, 
        config: RagPipelineConfig,
        processor: IRagProcessor,
        retriever: IRagRetriever,
        storage: IRagStorage
    ) -> bool:
        """
        创建RAG管道
        
        Args:
            pipeline_id: 管道ID
            config: 管道配置
            processor: 文档处理器
            retriever: 检索器
            storage: 存储接口
            
        Returns:
            是否创建成功
        """
        return self.rag_manager.create_pipeline(pipeline_id, config, processor, retriever, storage)

    @tool_action("rag_get_stats", "获取RAG统计信息")
    def _get_stats(self, pipeline_id: str) -> Dict[str, Any]:
        """
        获取RAG统计信息
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            统计信息字典
        """
        return self.rag_manager.get_stats(pipeline_id)


def init_rag_tools(rag_manager: RagManager):
    """
    初始化RAG工具
    
    Args:
        rag_manager: RAG管理器实例
        
    Returns:
        配置好的RAG工具实例
    """
    return RagTool(rag_manager)