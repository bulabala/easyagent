"""
ShortTermMemory 测试样例
测试短期记忆功能，包括添加、检索、更新和删除记忆等操作
"""

import sys
import os
# 将项目根目录添加到Python路径中，确保能够正确导入模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from memorys.memory import ShortTermMemory
from datetime import timedelta


def get_embedding_from_local_ollama(text: str):
    """
    使用本地Ollama的mxbai-embedding模型生成嵌入向量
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


def test_short_term_memory_basic_operations():
    """
    测试ShortTermMemory的基本操作：添加、检索、更新和删除
    """
    print("开始测试ShortTermMemory基本操作...")
    
    # 创建ShortTermMemory实例
    stm = ShortTermMemory(
        max_capacity=100,  # 设置最大容量为100条
        retention_time=timedelta(minutes=30)  # 设置保留时间为30分钟
    )
    
    # 测试添加记忆
    print("\n1. 测试添加记忆:")
    metadata = {"category": "test", "priority": "high"}
    memory_entry = stm.add_memory("今天学习了ShortTermMemory的使用方法", metadata)
    print(f"   添加的记忆ID: {memory_entry.id}")
    print(f"   记忆内容: {memory_entry.content}")
    print(f"   记忆元数据: {memory_entry.metadata}")
    
    # 测试通过ID获取记忆
    print("\n2. 测试通过ID获取记忆:")
    retrieved_memory = stm.get_memory_by_id(memory_entry.id)
    if retrieved_memory:
        print(f"   获取到的记忆内容: {retrieved_memory.content}")
        print(f"   获取到的记忆元数据: {retrieved_memory.metadata}")
    else:
        print("   未找到对应的记忆")
    
    # 测试检索记忆
    print("\n3. 测试检索记忆:")
    search_results = stm.retrieve_memories("学习", limit=5)
    print(f"   检索到 {len(search_results)} 条相关记忆")
    for idx, mem in enumerate(search_results):
        print(f"   结果 {idx + 1}: {mem.content}")
    
    # 测试更新记忆
    print("\n4. 测试更新记忆:")
    update_success = stm.update_memory(
        memory_id=memory_entry.id,
        content="今天深入学习了ShortTermMemory的使用方法和原理",
        metadata={"category": "study", "priority": "medium", "updated": True}
    )
    print(f"   更新结果: {'成功' if update_success else '失败'}")
    
    # 再次获取更新后的记忆
    updated_memory = stm.get_memory_by_id(memory_entry.id)
    if updated_memory:
        print(f"   更新后的记忆内容: {updated_memory.content}")
        print(f"   更新后的记忆元数据: {updated_memory.metadata}")
    
    # 测试删除记忆
    print("\n5. 测试删除记忆:")
    delete_success = stm.delete_memory(memory_entry.id)
    print(f"   删除结果: {'成功' if delete_success else '失败'}")
    
    # 尝试再次获取已删除的记忆
    deleted_memory = stm.get_memory_by_id(memory_entry.id)
    if not deleted_memory:
        print("   已确认记忆被删除")
    else:
        print("   记忆仍然存在")
    
    print("\nShortTermMemory基本操作测试完成!")


def test_short_term_memory_with_embedding():
    """
    测试ShortTermMemory与嵌入模型的集成
    """
    print("\n\n开始测试ShortTermMemory与嵌入模型的集成...")
    
    # 模拟一个简单的嵌入模型（实际应用中可能是OpenAI Embeddings或其他模型）
    def mock_embedding_model(text: str):
        # 这只是一个模拟的嵌入模型，实际应用中应该使用真正的嵌入模型
        return [float(ord(c)) for c in text[:10]]  # 简单将字符转换为数字
    
    # 创建带有Ollama嵌入模型的ShortTermMemory实例
    stm = ShortTermMemory(
        max_capacity=50,
        retention_time=timedelta(minutes=15),
        embedding_model=get_embedding_from_local_ollama
    )
    
    # 添加几条记忆
    stm.add_memory("我喜欢编程", {"topic": "programming"})
    stm.add_memory("人工智能很有趣", {"topic": "AI"})
    stm.add_memory("机器学习是AI的一个分支", {"topic": "ML"})
    stm.add_memory("深度学习需要大量数据", {"topic": "DL"})
    
    # 使用文本查询进行检索（会使用嵌入模型计算相似度）
    print("使用'AI技术'进行相似性检索:")
    search_results = stm.retrieve_memories("AI技术", limit=3)
    for idx, mem in enumerate(search_results):
        print(f"   结果 {idx + 1}: {mem.content} (主题: {mem.metadata.get('topic')})")
    
    print("\nShortTermMemory与嵌入模型集成测试完成!")


def test_short_term_memory_capacity_management():
    """
    测试ShortTermMemory的容量管理功能
    """
    print("\n\n开始测试ShortTermMemory的容量管理...")
    
    # 创建一个容量很小的ShortTermMemory用于测试
    stm = ShortTermMemory(
        max_capacity=3,  # 设置容量为3
        embedding_model=get_embedding_from_local_ollama  # 使用Ollama嵌入模型
    )
    
    # 添加超过容量的记忆
    print("添加4条记忆到容量为3的ShortTermMemory中:")
    ids = []
    for i in range(4):
        memory = stm.add_memory(f"测试记忆 {i+1}", {"index": i+1})
        ids.append(memory.id)
        print(f"   添加记忆: {memory.content}")
    
    # 检查当前记忆数量
    print(f"\n当前记忆数量: {len(stm.storage.memories)}")
    
    # 检索所有记忆
    all_memories = stm.retrieve_memories("", limit=10)
    print(f"检索到 {len(all_memories)} 条记忆")
    for mem in all_memories:
        print(f"   - {mem.content}")
    
    print("\nShortTermMemory容量管理测试完成!")


if __name__ == "__main__":
    print("=" * 60)
    print("开始执行ShortTermMemory测试")
    print("=" * 60)
    
    test_short_term_memory_basic_operations()
    test_short_term_memory_with_embedding()
    test_short_term_memory_capacity_management()
    
    print("\n" + "=" * 60)
    print("ShortTermMemory测试完成!")
    print("=" * 60)