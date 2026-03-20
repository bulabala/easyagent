"""
记忆存储模块，包含存储基类和各种存储实现
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union, Callable
from datetime import datetime, timedelta
import sqlite3
import threading
import logging
import os
import json
from .memory import MemoryEntry
import time

logger = logging.getLogger(__name__)


class MemoryStorage(ABC):
    """
    记忆存储基类
    """
    
    @abstractmethod
    def add_memory(
        self,
        memory_entry: MemoryEntry
    ) -> str:
        """
        添加记忆
        
        Args:
            memory_entry: MemoryEntry对象
            
        Returns:
            添加的记忆条目的ID
        """
        pass
    
    @abstractmethod
    def get_memory(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        获取单个记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        pass
    
    @abstractmethod
    def search_memories(
        self,
        query_embedding: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        搜索记忆
        
        Args:
            query_embedding: 查询文本（用于语义相似度搜索）
            filters: 自定义过滤条件字典，支持更复杂的业务查询
            
        Returns:
            匹配的记忆条目列表
        """
        pass
    
    @abstractmethod
    def update_memory(self, memory_entry: MemoryEntry) -> bool:
        """
        使用MemoryEntry对象更新记忆
        
        参数：
            memory_entry: 包含完整或部分更新信息的MemoryEntry对象
                         id字段用于定位，其他字段为None表示不更新
        
        返回：
            是否更新成功
        """
        pass
    
    @abstractmethod
    def delete_memory(self, memory_id: str) -> bool:
        """
        删除记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            是否删除成功
        """
        pass
    
    @abstractmethod
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息
        
        Returns:
            包含存储统计信息的字典
        """
        pass


class InMemoryStorage(MemoryStorage):
    """
    内存存储实现，用于短期记忆或临时存储
    """
    
    def __init__(self, capacity: int = 1000, ttl_seconds: int = 1800, embedding_model=None):
        """
        初始化内存存储
        
        Args:
            capacity: 存储容量
            ttl_seconds: TTL（生存时间）秒数，默认30分钟
            embedding_model: 嵌入模型，用于相似度计算
        """
        self.max_capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.memories = {}  # 存储MemoryEntry对象
        self.timestamps = {}  # 存储时间戳
        self.embedding_model = embedding_model
        
        # 启动清理线程
        self.cleanup_thread = threading.Thread(target=self._cleanup_expired, daemon=True)
        self.cleanup_thread.start()
    
    def _cleanup_expired(self):
        """
        定期清理过期的记忆
        """
        while True:
            time.sleep(60)  # 每分钟检查一次
            self._expire_old_memories()
    
    def _expire_old_memories(self):
        """
        清理过期的记忆
        """
        now = datetime.now()
        expired_ids = [
            memory_id for memory_id, timestamp in self.timestamps.items()
            if (now - timestamp).total_seconds() > self.ttl_seconds
        ]
        
        for memory_id in expired_ids:
            self.memories.pop(memory_id, None)
            self.timestamps.pop(memory_id, None)
    
    def _remove_lowest_priority_memory(self):
        """
        删除优先级最低的记忆
        """
        if not self.memories:
            return
        
        # 按重要性升序排列，找到重要性最低的记忆
        lowest_priority_id = min(
            self.memories.keys(),
            key=lambda x: (self.memories[x].importance, self.timestamps[x])
        )
        
        # 删除重要性最低的记忆
        self.memories.pop(lowest_priority_id)
        self.timestamps.pop(lowest_priority_id)
    
    def add_memory(
        self,
        memory_entry: MemoryEntry
    ) -> str:
        """
        添加记忆到内存存储
        
        Args:
            memory_entry: MemoryEntry对象
            
        Returns:
            添加的记忆条目的ID
        """
        # 如果没有提供embedding且有嵌入模型，则计算embedding
        if memory_entry.vector_embedding is None and self.embedding_model is not None:
            memory_entry.vector_embedding = self.embedding_model(memory_entry.content)
        
        # 检查容量是否已满，如果是，则删除优先级最低的记忆
        if len(self.memories) >= self.max_capacity:
            self._remove_lowest_priority_memory()
        
        # 清理过期记忆
        self._expire_old_memories()
        
        # 将memory_entry添加到存储
        self.memories[memory_entry.id] = memory_entry
        self.timestamps[memory_entry.id] = datetime.now()
        
        return memory_entry.id
    
    def get_memory(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        获取单个记忆
        """
        # 清理过期记忆
        self._expire_old_memories()
        
        memory = self.memories.get(memory_id)
        if memory:
            self.timestamps[memory_id] = datetime.now()  # 更新访问时间
        return memory
    
    def search_memories(
        self,
        query_embedding: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        搜索记忆，结合语义相似度查询和业务查询
        
        Args:
            query_embedding: 查询文本（用于语义相似度搜索）
            filters: 自定义过滤条件字典，支持更复杂的业务查询
            
        Returns:
            匹配的记忆条目列表
        """
        # 清理过期记忆
        self._expire_old_memories()
        
        # 首先应用业务过滤条件
        results = []
        for memory in self.memories.values():
            # 检查过滤条件
            if filters:
                match = True
                for key, value in filters.items():
                    # 检查内存项是否有这个属性
                    if hasattr(memory, key):
                        attr_value = getattr(memory, key)
                        # 如果值是字典，表示有操作符
                        if isinstance(value, dict):
                            for op, val in value.items():
                                if op == "gt" and not (attr_value > val):
                                    match = False
                                    break
                                elif op == "lt" and not (attr_value < val):
                                    match = False
                                    break
                                elif op == "gte" and not (attr_value >= val):
                                    match = False
                                    break
                                elif op == "lte" and not (attr_value <= val):
                                    match = False
                                    break
                                elif op == "ne" and not (attr_value != val):
                                    match = False
                                    break
                                elif op == "in" and not (attr_value in val):
                                    match = False
                                    break
                                elif op == "like" and not (isinstance(attr_value, str) and val.lower() in attr_value.lower()):
                                    match = False
                                    break
                                elif op == "between" and not (val[0] <= attr_value <= val[1]):
                                    match = False
                                    break
                        # 如果值不是字典，直接比较
                        elif attr_value != value:
                            match = False
                    
                    # 如果属性不存在且filter中有这个键，则不匹配
                    else:
                        match = False
                        
                    if not match:
                        break
                
                if not match:
                    continue
            
            results.append(memory)
        
        # 如果提供了查询文本，则使用嵌入模型计算相似度
        if query_embedding and self.embedding_model is not None:
            query_vector = self.embedding_model(query_embedding)
            # 使用余弦相似度对结果进行排序
            results.sort(
                key=lambda m: self._cosine_similarity(query_vector, m.vector_embedding or m.embedding) if (m.vector_embedding or m.embedding) else 0,
                reverse=True
            )
        else:
            # 按重要性降序排列
            results.sort(key=lambda m: m.importance, reverse=True)
        
        # 应用限制
        return results[:10]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        计算两个向量的余弦相似度
        """
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = sum(a * a for a in vec1) ** 0.5
        magnitude2 = sum(b * b for b in vec2) ** 0.5
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def update_memory(
        self,
        memory_entry: MemoryEntry
    ) -> bool:
        """
        更新记忆
        """
        memory_id = memory_entry.id
        if memory_id not in self.memories:
            return False
        
        memory = self.memories[memory_id]
        
        # 只有当新值不为None时才更新相应字段
        if memory_entry.content is not None:
            memory.content = memory_entry.content
        if memory_entry.importance is not None:
            memory.importance = memory_entry.importance
        if memory_entry.vector_embedding is not None:
            memory.vector_embedding = memory_entry.vector_embedding
        if memory_entry.metadata is not None:
            memory.metadata = memory_entry.metadata
        if memory_entry.conversation_id is not None:
            memory.conversation_id = memory_entry.conversation_id
        if memory_entry.source_agent is not None:
            memory.source_agent = memory_entry.source_agent
        if memory_entry.memory_type is not None:
            memory.memory_type = memory_entry.memory_type
        if memory_entry.decay_factor is not None:
            memory.decay_factor = memory_entry.decay_factor
        if memory_entry.is_abstracted is not None:
            memory.is_abstracted = memory_entry.is_abstracted
        if memory_entry.abstracted_from is not None:
            memory.abstracted_from = memory_entry.abstracted_from
        
        return True
    
    def delete_memory(self, memory_id: str) -> bool:
        """
        删除记忆
        """
        if memory_id in self.memories:
            del self.memories[memory_id]
            del self.timestamps[memory_id]
            return True
        return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息
        """
        # 清理过期记忆
        self._expire_old_memories()
        
        return {
            "count": len(self.memories),
            "capacity": self.max_capacity,
            "storage_type": "memory",
            "ttl_seconds": self.ttl_seconds
        }
