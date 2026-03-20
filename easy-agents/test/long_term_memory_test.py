import unittest
import tempfile
import os
from memorys.memory import LongTermMemory
from memorys.memory import MemoryEntry
from memorys.hybrid_memory_store import HybridStorage, QdrantStorage, SQLiteStorage


def get_embedding_from_local_ollama(text: str):
    """
    使用本地Ollama的mxbai-embed-large模型生成嵌入向量
    """
    try:
        import ollama
        response = ollama.embeddings(model='mxbai-embed-large', prompt=text)
        return response['embedding']
    except ImportError:
        print("警告: 未安装ollama库，请运行 'pip install ollama' 安装")
        return [0.0] * 10  # 返回一个默认的10维向量作为占位符
    except Exception as e:
        print(f"调用Ollama嵌入模型时发生错误: {e}")
        return [0.0] * 10  # 返回一个默认的10维向量作为占位符


class TestLongTermMemory(unittest.TestCase):
    def setUp(self):
        """
        测试前准备，创建一个临时数据库文件用于测试
        """
        # 创建临时数据库文件
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        
        # 使用Ollama嵌入模型和Qdrant配置初始化LongTermMemory实例
        self.memory = LongTermMemory(
            db_path=self.temp_db.name,
            embedding_model=get_embedding_from_local_ollama,
            qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
            qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
            qdrant_collection_name="test_long_term_memory"
        )

    def tearDown(self):
        """
        测试后清理，删除临时数据库文件
        """
        os.unlink(self.temp_db.name)

    def test_add_memory(self):
        """
        测试添加记忆功能
        """
        content = "今天天气很好"
        extra = {"importance": 2.0, "category": "weather"}
        
        memory_entry = self.memory.add_memory(content, extra)
        
        # 验证返回的对象是MemoryEntry类型
        self.assertIsInstance(memory_entry, MemoryEntry)
        self.assertEqual(memory_entry.content, content)
        self.assertEqual(memory_entry.importance, 2.0)
        self.assertIsNotNone(memory_entry.vector_embedding)

    def test_get_memory_by_id(self):
        """
        测试根据ID获取记忆功能
        """
        content = "测试记忆内容"
        extra = {"importance": 1.5}
        
        memory_entry = self.memory.add_memory(content, extra)
        retrieved_memory = self.memory.get_memory_by_id(memory_entry.id)
        
        self.assertIsNotNone(retrieved_memory)
        self.assertEqual(retrieved_memory.content, content)
        self.assertEqual(retrieved_memory.importance, 1.5)

    def test_update_memory_content_and_embedding_sync(self):
        """
        测试更新记忆内容时，嵌入向量也同步更新
        """
        content = "原始内容"
        extra = {"importance": 1.0}
        
        memory_entry = self.memory.add_memory(content, extra)
        original_embedding = memory_entry.vector_embedding
        
        # 更新内容
        new_content = "更新后的内容"
        update_success = self.memory.update_memory(
            memory_entry.id, 
            extra={"content": new_content}
        )
        
        self.assertTrue(update_success)
        
        # 获取更新后的记忆
        updated_memory = self.memory.get_memory_by_id(memory_entry.id)
        self.assertEqual(updated_memory.content, new_content)
        
        # 验证嵌入向量已更新
        self.assertNotEqual(updated_memory.vector_embedding, original_embedding)
        
        # 验证新嵌入向量与新内容匹配
        expected_new_embedding = get_embedding_from_local_ollama(new_content)
        self.assertEqual(updated_memory.vector_embedding, expected_new_embedding)

    def test_update_memory_partial_fields(self):
        """
        测试部分字段更新功能
        """
        content = "测试内容"
        extra = {"importance": 1.0, "category": "test"}
        
        memory_entry = self.memory.add_memory(content, extra)
        
        # 只更新importance，不改变content
        update_success = self.memory.update_memory(
            memory_entry.id, 
            extra={"importance": 3.0}
        )
        
        self.assertTrue(update_success)
        
        updated_memory = self.memory.get_memory_by_id(memory_entry.id)
        self.assertEqual(updated_memory.content, content)  # 内容不变
        self.assertEqual(updated_memory.importance, 3.0)  # 重要性已更新
        self.assertEqual(updated_memory.memory_type, "long_term")  # 其他字段也不变

    def test_retrieve_memories(self):
        """
        测试检索记忆功能
        """
        # 添加一些测试记忆
        self.memory.add_memory("第一次会议的笔记", {"category": "meeting"})
        self.memory.add_memory("第二次会议的笔记", {"category": "meeting"})
        self.memory.add_memory("购物清单", {"category": "task"})
        
        # 检索与会议相关的记忆
        results = self.memory.retrieve_memories("会议", limit=5)
        
        self.assertGreater(len(results), 0)
        # 检索结果可能包含语义相近的内容，所以不一定严格匹配
        # 但至少应返回一些结果

    def test_delete_memory(self):
        """
        测试删除记忆功能
        """
        content = "待删除的内容"
        extra = {"category": "temp"}
        
        memory_entry = self.memory.add_memory(content, extra)
        
        # 确认记忆已添加
        retrieved_memory = self.memory.get_memory_by_id(memory_entry.id)
        self.assertIsNotNone(retrieved_memory)
        
        # 删除记忆
        delete_success = self.memory.delete_memory(memory_entry.id)
        self.assertTrue(delete_success)
        
        # 确认记忆已被删除
        deleted_memory = self.memory.get_memory_by_id(memory_entry.id)
        self.assertIsNone(deleted_memory)

    def test_memory_persistence(self):
        """
        测试记忆持久化功能
        """
        content = "持久化测试内容"
        extra = {"importance": 2.5}
        
        memory_entry = self.memory.add_memory(content, extra)
        original_id = memory_entry.id
        
        # 创建一个新的LongTermMemory实例，使用相同的数据库
        new_memory_instance = LongTermMemory(
            db_path=self.temp_db.name,
            embedding_model=get_embedding_from_local_ollama,
            qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
            qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
            qdrant_collection_name="test_long_term_memory"
        )
        
        # 从新实例中获取记忆，应该能够找到
        retrieved_from_new_instance = new_memory_instance.get_memory_by_id(original_id)
        self.assertIsNotNone(retrieved_from_new_instance)
        self.assertEqual(retrieved_from_new_instance.content, content)
        self.assertEqual(retrieved_from_new_instance.importance, 2.5)

    def test_semantic_search(self):
        """
        测试语义搜索功能
        """
        # 添加一些相关记忆
        self.memory.add_memory("今天学习了Python编程语言", {"category": "education"})
        self.memory.add_memory("Python是一种非常流行的编程语言", {"category": "info"})
        self.memory.add_memory("我正在研究人工智能技术", {"category": "research"})
        self.memory.add_memory("机器学习是AI的重要分支", {"category": "research"})
        
        # 使用语义搜索查找与编程相关的内容
        results = self.memory.retrieve_memories("编程语言", limit=3)
        
        self.assertGreater(len(results), 0)
        
        # 检查是否至少有一个结果包含"编程"或"Python"
        found_relevant = False
        for result in results:
            if "编程" in result.content or "Python" in result.content:
                found_relevant = True
                break
                
        self.assertTrue(found_relevant, "语义搜索应该返回与查询相关的记忆")


if __name__ == '__main__':
    unittest.main()