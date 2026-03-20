"""
LongTermMemory 测试样例
测试长期记忆功能，包括添加、检索、更新和删除记忆等操作
"""

import sys
import os
# 将项目根目录添加到Python路径中，确保能够正确导入模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from memorys.memory import LongTermMemory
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


def test_long_term_memory_basic_operations():
    """
    测试LongTermMemory的基本操作：添加、检索、更新和删除
    """
    print("开始测试LongTermMemory基本操作...")
    
    # 创建LongTermMemory实例，使用Ollama嵌入模型和Qdrant配置
    ltm = LongTermMemory(
        db_path="test_long_term_memory.db",  # 使用测试数据库
        embedding_model=get_embedding_from_local_ollama,
        qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
        qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
        qdrant_collection_name="test_long_term_memory"
    )
    
    # 测试添加记忆
    print("\n1. 测试添加记忆:")
    extra = {"category": "test", "importance": 0.8, "source_agent": "test_agent"}
    memory_entry = ltm.add_memory("今天学习了LongTermMemory的使用方法", extra)
    print(f"   添加的记忆ID: {memory_entry.id}")
    print(f"   记忆内容: {memory_entry.content}")
    print(f"   记忆重要性: {memory_entry.importance}")
    print(f"   记忆元数据: {memory_entry.metadata}")
    
    # 测试通过ID获取记忆
    print("\n2. 测试通过ID获取记忆:")
    retrieved_memory = ltm.get_memory_by_id(memory_entry.id)
    if retrieved_memory:
        print(f"   获取到的记忆内容: {retrieved_memory.content}")
        print(f"   获取到的记忆重要性: {retrieved_memory.importance}")
        print(f"   获取到的记忆元数据: {retrieved_memory.metadata}")
    else:
        print("   未找到对应的记忆")
    
    # 测试检索记忆
    print("\n3. 测试检索记忆:")
    search_results = ltm.retrieve_memories("学习", limit=5)
    print(f"   检索到 {len(search_results)} 条相关记忆")
    for idx, mem in enumerate(search_results):
        print(f"   结果 {idx + 1}: {mem.content}")
    
    # 测试更新记忆
    print("\n4. 测试更新记忆:")
    update_success = ltm.update_memory(
        memory_id=memory_entry.id,
        extra={
            "content": "今天深入学习了LongTermMemory的使用方法和原理",
            "importance": 0.9,
        }
    )
    print(f"   更新结果: {'成功' if update_success else '失败'}")
    
    # 再次获取更新后的记忆
    updated_memory = ltm.get_memory_by_id(memory_entry.id)
    if updated_memory:
        print(f"   更新后的记忆内容: {updated_memory.content}")
        print(f"   更新后的记忆重要性: {updated_memory.importance}")
        print(f"   更新后的记忆元数据: {updated_memory.metadata}")
        print(f"   向量嵌入长度: {len(updated_memory.vector_embedding) if updated_memory.vector_embedding else 0}")
    
    # 测试删除记忆
    print("\n5. 测试删除记忆:")
    delete_success = ltm.delete_memory(memory_entry.id)
    print(f"   删除结果: {'成功' if delete_success else '失败'}")
    
    # 尝试再次获取已删除的记忆
    deleted_memory = ltm.get_memory_by_id(memory_entry.id)
    if not deleted_memory:
        print("   已确认记忆被删除")
    else:
        print("   记忆仍然存在")
    
    print("\nLongTermMemory基本操作测试完成!")


def test_long_term_memory_with_embedding():
    """
    测试LongTermMemory与嵌入模型的集成
    """
    print("\n\n开始测试LongTermMemory与嵌入模型的集成...")
    
    # 创建带有Ollama嵌入模型的LongTermMemory实例
    ltm = LongTermMemory(
        db_path="test_long_term_memory_embeddings.db",
        embedding_model=get_embedding_from_local_ollama,
        qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
        qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
        qdrant_collection_name="test_long_term_memory_embeddings"
    )
    
    # 添加几条记忆
    ltm.add_memory("我喜欢编程", {"topic": "programming", "importance": 0.7})
    ltm.add_memory("人工智能很有趣", {"topic": "AI", "importance": 0.8})
    ltm.add_memory("机器学习是AI的一个分支", {"topic": "ML", "importance": 0.9})
    ltm.add_memory("深度学习需要大量数据", {"topic": "DL", "importance": 0.85})
    ltm.add_memory("Python是一种多用途编程语言", {"topic": "programming", "importance": 0.75})
    
    # 使用文本查询进行检索（会使用嵌入模型计算相似度）
    print("\n使用'AI技术'进行相似性检索:")
    search_results = ltm.retrieve_memories("AI技术", limit=3)
    for idx, mem in enumerate(search_results):
        print(f"   结果 {idx + 1}: {mem.content} (主题: {mem.metadata.get('topic')}, 重要性: {mem.importance})")
    
    print("\n使用'编程'进行相似性检索:")
    search_results = ltm.retrieve_memories("编程", limit=3)
    for idx, mem in enumerate(search_results):
        print(f"   结果 {idx + 1}: {mem.content} (主题: {mem.metadata.get('topic')}, 重要性: {mem.importance})")
    
    print("\nLongTermMemory与嵌入模型集成测试完成!")


def test_content_embedding_sync():
    """
    测试内容更新时嵌入向量同步更新
    """
    print("\n\n开始测试内容与嵌入向量同步更新...")
    
    ltm = LongTermMemory(
        db_path="test_content_embedding_sync.db",
        embedding_model=get_embedding_from_local_ollama,
        qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
        qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
        qdrant_collection_name="test_content_embedding_sync"
    )
    
    # 添加一条初始记忆
    original_content = "这是一个关于Python编程的示例"
    extra = {"category": "programming", "importance": 0.7}
    memory_entry = ltm.add_memory(original_content, extra)
    original_embedding = memory_entry.vector_embedding
    
    print(f"原始内容: {original_content}")
    print(f"原始嵌入向量长度: {len(original_embedding)}")
    
    # 更新内容
    new_content = "这是一个关于人工智能和机器学习的示例"
    update_success = ltm.update_memory(
        memory_id=memory_entry.id,
        extra={"content": new_content}
    )
    
    print(f"内容更新成功: {update_success}")
    print(f"新内容: {new_content}")
    
    # 获取更新后的记忆
    updated_memory = ltm.get_memory_by_id(memory_entry.id)
    new_embedding = updated_memory.vector_embedding
    
    print(f"新嵌入向量长度: {len(new_embedding)}")
    print(f"嵌入向量是否已更改: {original_embedding != new_embedding}")
    
    # 验证新嵌入向量与新内容匹配
    expected_embedding = get_embedding_from_local_ollama(new_content)
    embeddings_match = new_embedding == expected_embedding
    print(f"新嵌入向量是否与新内容匹配: {embeddings_match}")
    
    print("\n内容与嵌入向量同步更新测试完成!")


def test_persistence():
    """
    测试数据持久化
    """
    print("\n\n开始测试数据持久化...")
    
    # 创建第一个实例并添加数据
    ltm1 = LongTermMemory(
        db_path="test_persistence.db",
        embedding_model=get_embedding_from_local_ollama,
        qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
        qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
        qdrant_collection_name="test_persistence"
    )
    
    content = "持久化测试内容"
    extra = {"category": "test", "importance": 0.8}
    memory_entry = ltm1.add_memory(content, extra)
    print(f"在第一个实例中添加记忆: {memory_entry.id}")
    
    # 创建第二个实例，使用相同的数据源
    ltm2 = LongTermMemory(
        db_path="test_persistence.db",
        embedding_model=get_embedding_from_local_ollama,
        qdrant_url="https://4cabf63e-c05c-4b28-bb6e-8a3ffa42776f.us-east4-0.gcp.cloud.qdrant.io",
        qdrant_api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.N31AATlb_5lq0MziGZj7b3LBOcE5TrWxKeFJWAtZObw",
        qdrant_collection_name="test_persistence"
    )
    
    # 从第二个实例获取记忆
    retrieved_memory = ltm2.get_memory_by_id(memory_entry.id)
    if retrieved_memory:
        print(f"从第二个实例成功检索到记忆: {retrieved_memory.content}")
        print(f"记忆重要性: {retrieved_memory.importance}")
    else:
        print("未能从第二个实例检索到记忆")
    
    print("\n数据持久化测试完成!")


if __name__ == "__main__":
    print("=" * 60)
    print("开始执行LongTermMemory测试")
    print("=" * 60)
    
    test_long_term_memory_basic_operations()
    test_long_term_memory_with_embedding()
    test_content_embedding_sync()
    test_persistence()
    
    print("\n" + "=" * 60)
    print("LongTermMemory测试完成!")
    print("=" * 60)