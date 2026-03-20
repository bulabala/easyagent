import unittest
import tempfile
import os
from unittest.mock import Mock, MagicMock
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.manager import RagManager
from rag.config import RagPipelineConfig
from rag.interfaces import IRagProcessor, IRagRetriever, IRagStorage
from rag.document import Document
from tools.rag_tool import RagTool, init_rag_tools
from tools.tool_executor import ToolExecutor


# 尝试导入Ollama客户端
try:
    from openai import OpenAI
    ollama_available = True
except ImportError:
    ollama_available = False


def get_ollama_qwen_client():
    """
    获取Ollama qwen3:8b客户端
    """
    if not ollama_available:
        raise ImportError("openai库未安装，请运行: pip install openai")
    
    # 检查Ollama服务是否运行
    try:
        client = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama"  # Ollama不需要真正的API密钥，但必须提供
        )
        
        # 尝试列出模型以确认Ollama服务可用
        client.models.list()
        
        return client
    except Exception as e:
        print(f"无法连接到Ollama服务: {e}")
        print("确保Ollama服务正在运行 (ollama serve)")
        print("确保已拉取qwen3:8b模型 (ollama pull qwen3:8b)")
        raise


class SimpleRagProcessor(IRagProcessor):
    """简单的RAG处理器实现，用于测试"""
    
    def process_documents(self, documents):
        # 简单处理：返回相同的文档
        return documents


class SimpleRagRetriever(IRagRetriever):
    """简单的RAG检索器实现，用于测试"""
    
    def retrieve(self, query: str, pipeline_id: str, top_k: int = 5):
        # 简单检索：返回模拟结果
        return [Document(id="mock_doc", content=f"检索到的内容，查询: {query}")]


class SimpleRagStorage(IRagStorage):
    """简单的RAG存储实现，用于测试"""
    
    def __init__(self):
        self.documents = {}
        self.collections = {}

    def store_documents(self, pipeline_id: str, documents):
        self.documents[pipeline_id] = documents
        return True

    def load_documents(self, pipeline_id: str):
        return self.documents.get(pipeline_id, [])

    def delete_pipeline(self, pipeline_id: str):
        if pipeline_id in self.documents:
            del self.documents[pipeline_id]
        return True

    def _create_default_vector_store(self, dimension=None):
        # 模拟向量存储
        return None

    def index_chunks(self, store=None, chunks=None, cache_db=None, batch_size=64, rag_namespace="default"):
        # 模拟向量索引
        pass


class TestRagTool(unittest.TestCase):
    """
    RAG工具测试用例
    """
    
    def setUp(self):
        """
        测试前置准备
        """
        # 尝试创建Ollama qwen3:8b客户端
        try:
            llm_client = get_ollama_qwen_client()
        except Exception as e:
            print(f"无法连接到Ollama qwen3:8b服务: {e}, 使用Mock对象")
            llm_client = Mock()  # 如果无法连接到Ollama，则使用Mock
        
        # 创建RAG管理器
        self.rag_manager = RagManager(llm_client=llm_client)
        
        # 创建真实的处理器、检索器和存储
        self.processor = SimpleRagProcessor()
        self.retriever = SimpleRagRetriever()
        self.storage = SimpleRagStorage()
        
        # 创建RAG工具
        self.rag_tool = RagTool(self.rag_manager)
        
        # 创建工具执行器并初始化RAG工具
        self.tool_executor = ToolExecutor()
        init_rag_tools(self.rag_manager, self.tool_executor)

    def test_create_pipeline(self):
        """
        测试创建RAG管道功能
        """
        # 创建配置
        config = RagPipelineConfig(
            chunk_size=512,
            chunk_overlap=50,
            embedding_dim=384
        )
        
        # 创建管道
        pipeline_id = "test_pipeline"
        result = self.rag_tool.create_pipeline(
            pipeline_id=pipeline_id,
            config=config,
            processor=self.processor,
            retriever=self.retriever,
            storage=self.storage
        )
        
        # 验证管道是否创建成功
        self.assertTrue(result)
        self.assertIn(pipeline_id, self.rag_manager._pipelines)
        
        # 验证管道组件是否正确设置
        pipeline = self.rag_manager._pipelines[pipeline_id]
        self.assertEqual(pipeline["config"], config)
        self.assertEqual(pipeline["processor"], self.processor)
        self.assertEqual(pipeline["retriever"], self.retriever)
        self.assertEqual(pipeline["storage"], self.storage)

    def test_add_documents(self):
        """
        测试添加文档功能
        """
        # 首先创建一个管道
        config = RagPipelineConfig()
        pipeline_id = "test_pipeline"
        self.rag_manager.create_pipeline(
            pipeline_id=pipeline_id,
            config=config,
            processor=self.processor,
            retriever=self.retriever,
            storage=self.storage
        )
        
        # 创建临时文档文件
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as temp_file:
            temp_file.write("这是一个测试文档内容，用于验证添加文档功能是否正常工作。")
            temp_file_path = temp_file.name
        
        try:
            # 添加文档
            result = self.rag_tool.add_documents(
                pipeline_id=pipeline_id,
                file_paths=[temp_file_path]
            )
            
            # 验证添加是否成功
            self.assertTrue(result)
        finally:
            # 清理临时文件
            os.remove(temp_file_path)

    def test_query_rag(self):
        """
        测试RAG查询功能
        """
        # 首先创建一个管道
        config = RagPipelineConfig()
        pipeline_id = "test_pipeline"
        self.rag_manager.create_pipeline(
            pipeline_id=pipeline_id,
            config=config,
            processor=self.processor,
            retriever=self.retriever,
            storage=self.storage
        )
        
        # 将管道状态设置为READY
        from rag.manager import RagPipelineStatus
        self.rag_manager._pipelines[pipeline_id]["status"] = RagPipelineStatus.READY
        
        # 执行查询
        query_result = self.rag_tool.query_rag(
            pipeline_id=pipeline_id,
            query_text="测试查询内容",
            top_k=5
        )
        
        # 验证查询结果
        self.assertIsNotNone(query_result)
        self.assertIn("context", query_result)
        self.assertIn("sources", query_result)
        self.assertIn("answer", query_result)
        
        # 验证context和sources是否包含预期内容
        self.assertIsInstance(query_result["context"], list)
        self.assertIsInstance(query_result["sources"], list)

    def test_get_stats(self):
        """
        测试获取统计信息功能
        """
        # 首先创建一个管道
        config = RagPipelineConfig()
        pipeline_id = "test_pipeline"
        self.rag_manager.create_pipeline(
            pipeline_id=pipeline_id,
            config=config,
            processor=self.processor,
            retriever=self.retriever,
            storage=self.storage
        )
        
        # 获取统计信息
        stats = self.rag_tool.get_stats(pipeline_id=pipeline_id)
        
        # 验证统计信息是否包含必要字段
        self.assertIsNotNone(stats)
        self.assertIn("pipeline_id", stats)
        self.assertIn("status", stats)
        self.assertIn("config", stats)
        self.assertIn("components", stats)
        
        # 验证统计信息中的值
        self.assertEqual(stats["pipeline_id"], pipeline_id)
        self.assertEqual(stats["status"], self.rag_manager._pipelines[pipeline_id]["status"].value)
        self.assertEqual(stats["config"]["chunk_size"], config.chunk_size)

    def test_tool_registration(self):
        """
        测试工具是否正确注册到工具执行器
        """
        # 检查所有必需的工具是否已注册
        available_tools = self.tool_executor.getAvailableTools()
        
        # 验证工具是否已注册
        self.assertIn("query_rag", self.tool_executor.tools)
        self.assertIn("add_documents", self.tool_executor.tools)
        self.assertIn("create_pipeline", self.tool_executor.tools)
        self.assertIn("get_stats", self.tool_executor.tools)
        
        # 验证工具描述是否正确
        self.assertIn("执行RAG查询", self.tool_executor.tools["query_rag"]["description"])
        self.assertIn("添加文档到RAG系统", self.tool_executor.tools["add_documents"]["description"])
        self.assertIn("创建RAG管道", self.tool_executor.tools["create_pipeline"]["description"])
        self.assertIn("获取RAG管道统计信息", self.tool_executor.tools["get_stats"]["description"])


if __name__ == '__main__':
    # 运行测试
    unittest.main()