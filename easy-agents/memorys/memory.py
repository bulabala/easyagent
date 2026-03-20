"""
记忆模块基础类定义，包含记忆条目类、记忆基类、长期记忆类、短期记忆类
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime


class MemoryEntry:
    """
    记忆条目类，用于定义每条记忆的格式和信息
    支持动态添加任意属性
    """
    
    def __init__(self, id: str, content: str, memory_type: str = "long_term",
                 conversation_id: Optional[str] = None, 
                 timestamp: datetime = None,
                 importance: float = 1.0, decay_factor: float = 1.0,
                 source_agent: str = "default_agent", 
                 metadata: Dict[str, Any] = None,
                 vector_embedding: Optional[bytes] = None,
                 is_abstracted: bool = False,
                 abstracted_from: List[str] = None,
                 agent_id: Optional[str] = None, 
                 **kwargs):
        """
        初始化记忆条目
        
        Args:
            id: 记忆ID
            content: 记忆内容
            memory_type: 记忆类型 (long_term/short_term)
            conversation_id: 对话ID
            timestamp: 时间戳
            importance: 重要性评分
            decay_factor: 衰减因子
            source_agent: 记忆信息来源智能体
            metadata: 元数据
            vector_embedding: 向量嵌入
            is_abstracted: 是否为抽象记忆
            abstracted_from: 抽象来源记忆ID列表
            agent_id: 记忆所属智能体ID
            **kwargs: 额外的关键字参数，将作为实例属性设置
        """
        self.id = id
        self.content = content
        self.memory_type = memory_type
        self.conversation_id = conversation_id
        self.timestamp = timestamp or datetime.now()
        self.importance = importance
        self.decay_factor = decay_factor
        self.source_agent = source_agent
        self.metadata = metadata or {}
        self.vector_embedding = vector_embedding
        self.is_abstracted = is_abstracted
        self.abstracted_from = abstracted_from or []
        self.agent_id = agent_id
        
        # 设置额外的属性
        for key, value in kwargs.items():
            setattr(self, key, value)


    def add_extra_field(self, key: str, value: Any) -> None:
        """
        添加额外的自定义属性
        
        Args:
            key: 属性名
            value: 属性值
        """
        setattr(self, key, value)
    
    def get_extra_field(self, key: str) -> Any:
        """
        获取额外的自定义属性
        
        Args:
            key: 属性名
            
        Returns:
            属性值
        """
        return getattr(self, key)
    
    def remove_extra_field(self, key: str) -> bool:
        """
        移除额外的自定义属性
        
        Args:
            key: 属性名
            
        Returns:
            是否移除成功
        """
        if hasattr(self, key):
            delattr(self, key)
            return True
        return False
    
    def update_extra_fields(self, **kwargs) -> None:
        """
        批量更新额外的自定义属性
        
        Args:
            **kwargs: 关键字参数
        """
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def should_decay(self) -> bool:
        """
        判断记忆是否应该衰减
        
        Returns:
            是否应该衰减
        """
        return self.memory_type == "episodic" and not self.is_abstracted
    
    def calculate_current_importance(self) -> float:
        """
        基于时间衰减计算当前重要性
        
        Returns:
            当前重要性评分
        """
        time_diff = (datetime.now() - self.timestamp).total_seconds() / 86400  # 天数
        return self.importance * (self.decay_factor ** time_diff)
    
    def __repr__(self) -> str:
        """
        返回对象的字符串表示
        """
        attrs = [f"{k}={v!r}" for k, v in self.__dict__.items()]
        return f"{self.__class__.__name__}({', '.join(attrs)})"


class MemoryBase(ABC):
    """
    记忆基类，用于创建多种类型的记忆
    """
    
    @abstractmethod
    def get_memory_info(self) -> Dict[str, Any]:
        """
        获取记忆信息（类别描述、数量、格式等元信息）
        
        Returns:
            包含记忆信息的字典
        """
        pass
    
    @abstractmethod
    def add_memory(self, content: str, extra: Dict[str, Any] = None) -> MemoryEntry:
        """
        添加记忆
        
        Args:
            content: 记忆内容（必需）
            extra: 额外属性字典，包含记忆的其他字段（可选）
            
        Returns:
            创建的记忆条目
        """
        pass
    
    @abstractmethod
    def retrieve_memories(self, query: str, filters: Optional[Dict[str, Any]] = None, limit: int = 5) -> List[MemoryEntry]:
        """
        检索记忆
        
        Args:
            query: 查询文本
            filters: 过滤条件字典，支持自定义过滤（可选）
            limit: 返回结果数量限制
            
        Returns:
            匹配的记忆条目列表
        """
        pass
    
    @abstractmethod
    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        根据ID获取记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        pass
    
    @abstractmethod
    def update_memory(self, memory_id: str, extra: Dict[str, Any] = None) -> bool:
        """
        更新记忆
        
        Args:
            memory_id: 要更新的记忆ID（必需）
            extra: 需要更新的字段字典（可选）
            
        Returns:
            是否更新成功
        """
        pass
    
    @abstractmethod
    def delete_memory(self, memory_id: str) -> bool:
        """
        删除记忆
        
        Args:
            memory_id: 要删除的记忆ID
            
        Returns:
            是否删除成功
        """
        pass


class LongTermMemory(MemoryBase):
    """
    长期记忆类，用于存储具体的事件和经历，保持事件的完整性和时间序列关系
    """
    
    def __init__(
        self, 
        storage=None, 
        embedding_model=None,
        db_path: str = "memory.db",
        qdrant_url: str = None,
        qdrant_api_key: str = None,
        qdrant_collection_name: str = "hello_agents_memory",
        qdrant_vector_size: int = 1024
    ):
        """
        初始化长期记忆存储
        
        Args:
            storage: 存储后端，默认使用混合存储
            embedding_model: 嵌入模型函数，将文本转换为向量
            db_path: SQLite数据库文件路径
            qdrant_url: Qdrant服务URL (如果为None则使用本地)
            qdrant_api_key: Qdrant服务API密钥
            qdrant_collection_name: Qdrant集合名称
            qdrant_vector_size: 向量维度大小
        """
        super().__init__()
        # 导入HybridStorage及相关的存储实现
        from .hybrid_memory_store import HybridStorage, QdrantStorage
        from .hybrid_memory_store import SQLiteStorage
        
        # 如果没有提供存储，则创建默认的混合存储
        if storage is None:
            # 创建SQLite存储实例
            sqlite_storage = SQLiteStorage(db_path=db_path)
            
            # 创建Qdrant存储实例，传递embedding_model和其他参数
            qdrant_storage = QdrantStorage(
                url=qdrant_url,
                api_key=qdrant_api_key,
                collection_name=qdrant_collection_name,
                vector_size=qdrant_vector_size,
                embedding_model=embedding_model
            )
            
            # 组合成HybridStorage
            storage = HybridStorage(sqlite_storage=sqlite_storage, qdrant_storage=qdrant_storage)
        
        self.embedding_model = embedding_model
        self.storage = storage
    
    def get_memory_info(self) -> Dict[str, Any]:
        """
        获取长期记忆的信息
        
        Returns:
            包含长期记忆信息的字典
        """
        pass
    
    def add_memory(self, content: str, extra: Dict[str, Any] = None) -> MemoryEntry:
        """
        添加长期记忆
        
        Args:
            content: 记忆内容（必需）
            extra: 额外属性字典，包含记忆的其他字段（可选）
            
        Returns:
            创建的记忆条目
        """
        from datetime import datetime
        import uuid
        
        # 生成唯一的记忆ID
        memory_id = str(uuid.uuid4())
        
        # 解析extra参数
        extra = extra or {}
        memory_type = extra.get('memory_type', 'long_term')
        conversation_id = extra.get('conversation_id')
        timestamp = extra.get('timestamp', datetime.now())
        importance = extra.get('importance', 1.0)
        decay_factor = extra.get('decay_factor', 1.0)
        source_agent = extra.get('source_agent', 'default_agent')
        metadata = extra.get('metadata', {})
        if self.embedding_model:
            vector_embedding = self.embedding_model(content)
        else:
            vector_embedding = extra.get('vector_embedding')
        is_abstracted = extra.get('is_abstracted', False)
        abstracted_from = extra.get('abstracted_from', [])
        agent_id = extra.get('agent_id')
        
        # 创建MemoryEntry对象
        memory_entry = MemoryEntry(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            conversation_id=conversation_id,
            timestamp=timestamp,
            importance=importance,
            decay_factor=decay_factor,
            source_agent=source_agent,
            metadata=metadata,
            vector_embedding=vector_embedding,
            is_abstracted=is_abstracted,
            abstracted_from=abstracted_from,
            agent_id=agent_id
        )
        
        # 使用存储后端添加记忆
        self.storage.add_memory(memory_entry=memory_entry)
        
        return memory_entry
    
    def retrieve_memories(self, query: str, filters: Optional[Dict[str, Any]] = None, limit: int = 5) -> List[MemoryEntry]:
        """
        检索长期记忆
        
        Args:
            query: 查询文本
            filters: 过滤条件字典，支持自定义过滤（可选）
            limit: 返回结果数量限制
            
        Returns:
            匹配的记忆条目列表
        """
        # 使用存储后端检索记忆
        return self.storage.search_memories(query_embedding=query, filters=filters)
    
    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        根据ID获取长期记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        # 使用存储后端获取记忆
        return self.storage.get_memory(memory_id)
    
    def update_memory(self, memory_id: str, extra: Dict[str, Any] = None) -> bool:
        """
        更新长期记忆
        
        Args:
            memory_id: 要更新的记忆ID（必需）
            extra: 需要更新的字段字典（可选）
            
        Returns:
            是否更新成功
        """
        # 获取现有记忆
        existing_memory = self.get_memory_by_id(memory_id)
        if not existing_memory:
            return False
        
        # 检查是否有内容更新
        content_updated = False
        if extra:
            for key, value in extra.items():
                if key == 'content':
                    content_updated = True
                if hasattr(existing_memory, key):
                    setattr(existing_memory, key, value)
        
        # 如果内容更新且有嵌入模型，则重新计算embedding
        if content_updated and self.embedding_model is not None:
            existing_memory.vector_embedding = self.embedding_model(existing_memory.content)
        
        # 使用存储后端更新记忆
        return self.storage.update_memory(memory_entry=existing_memory)
    
    def delete_memory(self, memory_id: str) -> bool:
        """
        删除长期记忆
        
        Args:
            memory_id: 要删除的记忆ID
            
        Returns:
            是否删除成功
        """
        # 使用存储后端删除记忆
        return self.storage.delete_memory(memory_id)
    
    def store_event_sequence(self, events: List[Dict[str, Any]]) -> str:
        """
        存储事件序列，保持时间顺序
        
        Args:
            events: 事件列表
            
        Returns:
            存储的序列ID
        """
        pass


class ShortTermMemory(MemoryBase):
    """
    短期记忆类，用于存储对话中产生的临时信息，存储在内存中并用TTL机制自动管理
    """
    
    def __init__(
        self, 
        storage = None, 
        retention_time = None, 
        embedding_model = None, 
        max_capacity: int = 100
    ):
        """
        初始化短期记忆存储
        
        Args:
            storage: 存储后端，默认使用内存存储
            retention_time: 最长保留时间，默认为30分钟
            embedding_model: 嵌入模型函数，将文本转换为向量
            max_capacity: 最大记忆条数，默认为1000
        """
        super().__init__()
        # 导入在memory_store模块中定义的InMemoryStorage
        from .memory_store import InMemoryStorage
        from datetime import timedelta
        
        # 设置默认的retention_time为30分钟
        if retention_time is None:
            retention_time = timedelta(minutes=30)
        
        self.embedding_model = embedding_model
        self.storage = storage or InMemoryStorage(
            max_capacity=max_capacity,
            retention_time=retention_time,
            embedding_model=embedding_model
        )
    
    def get_memory_info(self) -> Dict[str, Any]:
        """
        获取短期记忆的信息
        
        Returns:
            包含短期记忆信息的字典
        """
        pass
    
    def add_memory(self, content: str, extra: Dict[str, Any] = None) -> MemoryEntry:
        """
        添加短期记忆
        
        Args:
            content: 记忆内容（必需）
            extra: 额外属性字典，包含记忆的其他字段（可选）
            
        Returns:
            创建的记忆条目
        """
        from datetime import datetime
        import uuid
        
        # 生成唯一的记忆ID
        memory_id = str(uuid.uuid4())
        
        # 解析extra参数
        extra = extra or {}
        memory_type = extra.get('memory_type', 'short_term')
        conversation_id = extra.get('conversation_id')
        timestamp = extra.get('timestamp', datetime.now())
        importance = extra.get('importance', 1.0)
        decay_factor = extra.get('decay_factor', 1.0)
        source_agent = extra.get('source_agent', 'default_agent')
        metadata = extra.get('metadata', {})
        
        # 通过调用self.embedding_model计算vector_embedding
        vector_embedding = extra.get('vector_embedding')
        if vector_embedding is None and self.embedding_model is not None:
            vector_embedding = self.embedding_model(content)
        
        is_abstracted = extra.get('is_abstracted', False)
        abstracted_from = extra.get('abstracted_from', [])
        agent_id = extra.get('agent_id')
        
        # 创建MemoryEntry对象
        memory_entry = MemoryEntry(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            conversation_id=conversation_id,
            timestamp=timestamp,
            importance=importance,
            decay_factor=decay_factor,
            source_agent=source_agent,
            metadata=metadata,
            vector_embedding=vector_embedding,
            is_abstracted=is_abstracted,
            abstracted_from=abstracted_from,
            agent_id=agent_id
        )
        
        # 使用存储后端添加记忆
        self.storage.add_memory(memory_entry=memory_entry)
        
        return memory_entry
    
    def retrieve_memories(self, query: str, filters: Optional[Dict[str, Any]] = None, limit: int = 5) -> List[MemoryEntry]:
        """
        检索短期记忆
        
        Args:
            query: 查询文本
            filters: 过滤条件字典，支持自定义过滤（可选）
            limit: 返回结果数量限制
            
        Returns:
            匹配的记忆条目列表
        """
        # 使用存储后端检索记忆
        return self.storage.search_memories(query_embedding=query, filters=filters)
    
    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        根据ID获取短期记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        # 使用存储后端获取记忆
        return self.storage.get_memory(memory_id)
    
    def update_memory(self, memory_id: str, extra: Dict[str, Any] = None) -> bool:
        """
        更新短期记忆
        
        Args:
            memory_id: 要更新的记忆ID（必需）
            extra: 需要更新的字段字典（可选）
            
        Returns:
            是否更新成功
        """
        # 获取现有记忆
        existing_memory = self.get_memory_by_id(memory_id)
        if not existing_memory:
            return False
        
        # 检查是否有内容更新
        content_updated = False
        if extra:
            for key, value in extra.items():
                if key == 'content':
                    content_updated = True
                if hasattr(existing_memory, key):
                    setattr(existing_memory, key, value)
        
        # 如果内容更新且有嵌入模型，则重新计算embedding
        if content_updated and self.embedding_model is not None:
            existing_memory.vector_embedding = self.embedding_model(existing_memory.content)
        
        # 使用存储后端更新记忆
        return self.storage.update_memory(memory_entry=existing_memory)
    
    def delete_memory(self, memory_id: str) -> bool:
        """
        删除短期记忆
        
        Args:
            memory_id: 要删除的记忆ID
            
        Returns:
            是否删除成功
        """
        # 使用存储后端删除记忆
        return self.storage.delete_memory(memory_id)
    