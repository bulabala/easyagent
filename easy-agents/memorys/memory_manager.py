"""
记忆管理器模块，包含MemoryManager类
"""

from typing import List, Dict, Any, Optional
from .memory import MemoryEntry, MemoryBase, LongTermMemory, ShortTermMemory


class MemoryManager:
    """
    记忆管理器类，用于对智能体的记忆进行管理
    """
    
    def __init__(self):
        """
        初始化记忆管理器
        """
        self.memory_categories = {}  # 记忆分类目录，存储类别名到记忆实例的映射
        self.register_category("long_term", LongTermMemory())
        self.register_category("short_term", ShortTermMemory())
    
    def register_category(self, category_name: str, memory_instance: MemoryBase) -> bool:
        """
        注册一个新的记忆类别
        
        Args:
            category_name: 类别名称
            memory_instance: 对应的记忆类实例
            
        Returns:
            是否注册成功
        """
        if category_name in self.memory_categories:
            return False
        self.memory_categories[category_name] = memory_instance
        return True
    
    def _get_memory_by_category(self, category: str) -> Optional[MemoryBase]:
        """
        根据类别获取对应的记忆实例
        
        Args:
            category: 记忆类别
            
        Returns:
            对应的记忆实例，如果不存在则返回None
        """
        return self.memory_categories.get(category)
    
    def add_memory(self, memory_entry: MemoryEntry) -> bool:
        """
        添加记忆
        
        Args:
            memory_entry: 记忆条目
            
        Returns:
            是否添加成功
        """
        memory_instance = self._get_memory_by_category(memory_entry.category or "long_term")  # 默认使用长期记忆
        if memory_instance:
            # 准备extra字典，包含MemoryEntry的所有属性
            extra = {
                'memory_type': memory_entry.memory_type,
                'conversation_id': memory_entry.conversation_id,
                'timestamp': memory_entry.timestamp,
                'importance': memory_entry.importance,
                'decay_factor': memory_entry.decay_factor,
                'source_agent': memory_entry.source_agent,
                'metadata': memory_entry.metadata,
                'vector_embedding': memory_entry.vector_embedding,
                'is_abstracted': memory_entry.is_abstracted,
                'abstracted_from': memory_entry.abstracted_from,
                'agent_id': memory_entry.agent_id
            }
            # 添加任何额外的自定义属性
            for attr_name, attr_value in memory_entry.__dict__.items():
                if attr_name not in extra and not attr_name.startswith('_'):
                    extra[attr_name] = attr_value

            memory_instance.add_memory(memory_entry.content, extra=extra)
            return True
        return False
    
    def get_memory_by_id(self, memory_id: str, category: Optional[str] = None) -> Optional[MemoryEntry]:
        """
        根据ID查询记忆
        
        Args:
            memory_id: 记忆ID
            category: 记忆类别（可选），如果不指定则可能需要遍历所有类别
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        if category:
            memory_instance = self._get_memory_by_category(category)
            if memory_instance:
                return memory_instance.get_memory_by_id(memory_id)
        else:
            # 遍历所有类别寻找ID
            for memory_instance in self.memory_categories.values():
                memory = memory_instance.get_memory_by_id(memory_id)
                if memory:
                    return memory
        return None
    
    def search_memories_by_text(self, text: str, category: str = None, limit: int = 10, threshold: float = 0.5, filters: Optional[Dict[str, Any]] = None) -> List[MemoryEntry]:
        """
        根据文本按相似度检索记忆
        
        Args:
            text: 查询文本
            category: 特定类别（可选），如果不指定则在所有类别中搜索
            limit: 返回结果数量限制
            threshold: 相似度阈值
            filters: 过滤条件字典，支持自定义过滤（可选）
            
        Returns:
            匹配的记忆条目列表
        """
        results = []
        if category:
            memory_instance = self._get_memory_by_category(category)
            if memory_instance:
                results.extend(memory_instance.retrieve_memories(text, filters, limit))
        else:
            # 在所有类别中搜索
            for memory_instance in self.memory_categories.values():
                results.extend(memory_instance.retrieve_memories(text, filters, limit))
        
        # 按重要性排序并限制数量
        return sorted(results, key=lambda x: x.importance, reverse=True)[:limit]
    
    def update_memory(self, memory_id: str, category: str, extra: Dict[str, Any] = None) -> bool:
        """
        更新记忆
        
        Args:
            memory_id: 要更新的记忆ID
            category: 记忆类别
            extra: 需要更新的字段字典（可选）
            
        Returns:
            是否更新成功
        """
        memory_instance = self._get_memory_by_category(category)
        if memory_instance:
            return memory_instance.update_memory(memory_id, extra)
        return False
    
    def delete_memory(self, memory_id: str, category: str) -> bool:
        """
        删除记忆
        
        Args:
            memory_id: 要删除的记忆ID
            category: 记忆类别
            
        Returns:
            是否删除成功
        """
        memory_instance = self._get_memory_by_category(category)
        if memory_instance:
            return memory_instance.delete_memory(memory_id)
        return False
    
    def merge_memories(self, memory_ids: List[str], category: str, merged_content: str, merged_category: str = None) -> str:
        """
        将多条记忆合并为一条
        
        Args:
            memory_ids: 要合并的记忆ID列表
            category: 这些记忆所属的类别
            merged_content: 合并后的内容
            merged_category: 合并后记忆的类别
            
        Returns:
            新的记忆条目的ID
        """
        memory_instance = self._get_memory_by_category(category)
        if memory_instance:
            # 这里需要具体的MemoryBase实现支持合并记忆
            # 暂时返回空字符串，实际实现需要在具体的MemoryBase子类中完成
            pass
        return ""