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

from .memory_store import MemoryStorage

class SQLiteStorage(MemoryStorage):
    """
    SQLite存储类，用于长期记忆的持久化存储
    """
    
    _instances = {}  # 存储已创建的实例
    _initialized_dbs = set()  # 存储已初始化的数据库路径
    
    def __new__(cls, db_path: str = "memory.db"):
        """单例模式，同一路径只创建一个实例"""
        abs_path = os.path.abspath(db_path)
        if abs_path not in cls._instances:
            instance = super(SQLiteStorage, cls).__new__(cls)
            cls._instances[abs_path] = instance
        return cls._instances[abs_path]
    
    def __init__(self, db_path: str = "memory.db"):
        # 避免重复初始化
        if hasattr(self, '_initialized'):
            return
        
        self.db_path = db_path
        self.local = threading.local()
        
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        
        # 初始化数据库（只初始化一次）
        abs_path = os.path.abspath(db_path)
        if abs_path not in self._initialized_dbs:
            self._init_database()
            self._initialized_dbs.add(abs_path)
            logger.info(f"[OK] SQLite 记忆存储初始化完成: {db_path}")
        
        self._initialized = True
    
    def _get_connection(self):
        """获取线程本地连接"""
        if not hasattr(self.local, 'connection'):
            self.local.connection = sqlite3.connect(self.db_path)
            self.local.connection.row_factory = sqlite3.Row  # 使结果可以按列名访问
        return self.local.connection
    
    def _init_database(self):
        """初始化数据库表"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # 创建记忆主表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,               -- 记忆内容
                memory_type TEXT NOT NULL,           -- episodic:具体事件 / semantic:抽象知识
                conversation_id TEXT,                -- 所属对话ID（可为空，表示非对话记忆）
                timestamp DATETIME NOT NULL,         -- 记忆发生时间
                importance REAL DEFAULT 1.0,         -- 初始重要性(1.0-5.0)
                decay_factor REAL DEFAULT 1.0,       -- 衰减因子(0.5-2.0)，控制记忆衰减速度
                source_agent TEXT NOT NULL,          -- 记忆来源智能体
                vector_embedding BLOB,               -- 向量嵌入（用于相似性检索）
                is_abstracted BOOLEAN DEFAULT 0,     -- 是否为抽象化后的记忆
                abstracted_from TEXT,                -- 抽象来源的记忆ID列表（JSON数组）
                metadata JSON DEFAULT '{}',          -- 记忆扩展元数据
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
            )
        """)
        
        # 创建记忆-智能体关联表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_agents (
                memory_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                involvement_type TEXT NOT NULL,      -- direct/indirect/mentioned
                involvement_role TEXT,               -- speaker/listener/observer
                emotional_weight REAL DEFAULT 0.0,   -- 情感权重（正负值）
                metadata JSON DEFAULT '{}',          -- 参与详情
                PRIMARY KEY (memory_id, agent_id, involvement_type),
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            )
        """)
        
        # 创建对话表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT,                          -- 对话主题
                summary TEXT NOT NULL,               -- 对话摘要
                key_points JSON DEFAULT '[]',        -- 关键点列表
                start_time DATETIME NOT NULL,
                end_time DATETIME,
                participants JSON NOT NULL,          -- 参与者ID列表
                participant_roles JSON DEFAULT '{}', -- 参与者角色映射
                conversation_type TEXT,              -- chat/meeting/negotiation/debate
                sentiment_score REAL,                -- 整体情感倾向(-1.0到1.0)
                importance_score REAL DEFAULT 1.0,   -- 对话重要性评分
                derived_insights JSON DEFAULT '[]',  -- 从对话中提取的洞察
                follow_up_actions JSON DEFAULT '[]', -- 后续行动项
                metadata JSON DEFAULT '{}',          -- 扩展元数据
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # 创建优化的复合索引
        indexes = [
            # 记忆表索引
            "CREATE INDEX IF NOT EXISTS idx_memories_conversation ON memories (conversation_id, timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_memories_type_time ON memories (memory_type, timestamp DESC)",
            "CREATE INDEX IF NOT EXISTS idx_memories_source ON memories (source_agent, timestamp DESC)",
            "CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories (importance DESC, timestamp DESC)",
            "CREATE INDEX IF NOT EXISTS idx_memories_abstracted ON memories (is_abstracted, timestamp)",
            
            # 智能体关联表索引
            "CREATE INDEX IF NOT EXISTS idx_memory_agents_agent ON memory_agents (agent_id, memory_id)",
            "CREATE INDEX IF NOT EXISTS idx_memory_agents_type ON memory_agents (involvement_type, agent_id)",
            
            # 对话表索引
            "CREATE INDEX IF NOT EXISTS idx_conversations_time ON conversations (start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_conversations_participants ON conversations (participants)",
            "CREATE INDEX IF NOT EXISTS idx_conversations_importance ON conversations (importance_score DESC)"
        ]
        
        for index_sql in indexes:
            cursor.execute(index_sql)
        
        conn.commit()
        logger.info("[OK] SQLite 数据库表和索引创建完成")
    
    def add_memory(
        self,
        memory_entry: MemoryEntry
    ) -> str:
        """
        添加记忆到SQLite数据库
        
        Args:
            memory_entry: MemoryEntry对象
            
        Returns:
            添加的记忆条目的ID
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 使用MemoryEntry对象的属性
            entry_id = memory_entry.id
            entry_content = memory_entry.content
            entry_memory_type = memory_entry.memory_type
            entry_conversation_id = memory_entry.conversation_id
            entry_timestamp = memory_entry.timestamp.isoformat()
            entry_importance = memory_entry.importance
            entry_decay_factor = memory_entry.decay_factor
            entry_source_agent = memory_entry.source_agent
            entry_metadata = memory_entry.metadata
            entry_vector_embedding = memory_entry.vector_embedding
            entry_is_abstracted = memory_entry.is_abstracted
            entry_abstracted_from = memory_entry.abstracted_from
            
            # 处理向量嵌入：如果是列表则转换为JSON字符串再编码为字节
            vector_embedding_blob = entry_vector_embedding
            if isinstance(entry_vector_embedding, list):
                vector_embedding_blob = json.dumps(entry_vector_embedding).encode('utf-8')
            elif entry_vector_embedding is None:
                vector_embedding_blob = None
            
            # 将abstracted_from转换为JSON字符串
            abstracted_from_json = json.dumps(entry_abstracted_from)
            
            # 将metadata转换为JSON字符串
            metadata_json = json.dumps(entry_metadata)
            
            # 插入记忆数据
            cursor.execute("""
                INSERT INTO memories (
                    id, content, memory_type, conversation_id, timestamp, 
                    importance, decay_factor, source_agent, vector_embedding, 
                    is_abstracted, abstracted_from, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry_id,
                entry_content,
                entry_memory_type,
                entry_conversation_id,
                entry_timestamp,
                entry_importance,
                entry_decay_factor,
                entry_source_agent,
                vector_embedding_blob,
                entry_is_abstracted,
                abstracted_from_json,
                metadata_json
            ))
            
            conn.commit()
            logger.debug(f"Memory added successfully: {entry_id}")
            return entry_id
            
        except sqlite3.Error as e:
            logger.error(f"Error adding memory: {str(e)}")
            conn.rollback()
            return ""  # 返回空字符串表示失败
    
    def get_memory(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        从SQLite数据库获取单个记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            对应的记忆条目，如果不存在则返回None
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, content, conversation_id, source_agent, timestamp, 
                       importance, memory_type, decay_factor, vector_embedding, 
                       is_abstracted, abstracted_from, metadata
                FROM memories 
                WHERE id = ?
            """, (memory_id,))
            
            row = cursor.fetchone()
            if row:
                # 解析数据
                memory_data = dict(row)
                
                # 解析时间戳
                timestamp = datetime.fromisoformat(memory_data['timestamp'])
                
                # 解析embedding（如果存在）
                embedding = None
                if memory_data['vector_embedding']:
                    try:
                        embedding = json.loads(memory_data['vector_embedding'].decode('utf-8'))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        logger.warning(f"Could not decode embedding for memory {memory_data['id']}")
                
                # 创建MemoryEntry实例
                memory_entry = MemoryEntry(
                    id=memory_data['id'],
                    content=memory_data['content'],
                    metadata=memory_data.get('metadata', {}),  # 可以从另一个表或字段获取
                    timestamp=timestamp,
                    vector_embedding=embedding,
                    memory_type=memory_data.get('memory_type', 'long_term'),
                    importance=memory_data['importance'],
                    conversation_id=memory_data.get('conversation_id'),
                    source_agent=memory_data.get('source_agent')  # 使用source_agent作为agent_id
                )
                
                return memory_entry
            else:
                return None
                
        except sqlite3.Error as e:
            logger.error(f"Error getting memory {memory_id}: {str(e)}")
            return None

    def data_search(
        self,
        filters: Optional[Dict[str, Any]] = None,
        conversation_id: Optional[str] = None,
        source_agent: Optional[str] = None,
        is_abstracted: Optional[bool] = None,
        memory_type: Optional[str] = None,
        limit: int = 10
    ) -> List[MemoryEntry]:
        """
        专门的数据查询方法，支持复杂的业务条件查询
        
        Args:
            filters: 自定义过滤条件字典，支持更复杂的业务查询
            conversation_id: 所属对话ID
            source_agent: 来源智能体
            is_abstracted: 是否为抽象化后的记忆
            memory_type: 记忆类型
            limit: 返回结果数量限制
            
        Returns:
            匹配的记忆条目列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 构建查询条件
            where_conditions = ["1=1"]  # 便于拼接
            params = []
            
            if conversation_id:
                where_conditions.append("conversation_id = ?")
                params.append(conversation_id)
                
            if source_agent:
                where_conditions.append("source_agent = ?")
                params.append(source_agent)
                
            if is_abstracted is not None:
                where_conditions.append("is_abstracted = ?")
                params.append(1 if is_abstracted else 0)
                
            if memory_type:
                where_conditions.append("memory_type = ?")
                params.append(memory_type)
                
            # 处理自定义过滤器
            if filters:
                for key, value in filters.items():
                    # 支持各种比较操作符
                    if isinstance(value, dict):
                        # 如果值是字典，说明包含了操作符
                        for op, val in value.items():
                            if op == "gt":  # 大于
                                where_conditions.append(f"{key} > ?")
                                params.append(val)
                            elif op == "lt":  # 小于
                                where_conditions.append(f"{key} < ?")
                                params.append(val)
                            elif op == "gte":  # 大于等于
                                where_conditions.append(f"{key} >= ?")
                                params.append(val)
                            elif op == "lte":  # 小于等于
                                where_conditions.append(f"{key} <= ?")
                                params.append(val)
                            elif op == "ne":  # 不等于
                                where_conditions.append(f"{key} != ?")
                                params.append(val)
                            elif op == "in":  # 在某个列表中
                                placeholders = ",".join(["?" for _ in val])
                                where_conditions.append(f"{key} IN ({placeholders})")
                                params.extend(val)
                            elif op == "like":  # 模糊匹配
                                where_conditions.append(f"{key} LIKE ?")
                                params.append(f"%{val}%")
                            elif op == "between":  # 在某个范围内
                                where_conditions.append(f"{key} BETWEEN ? AND ?")
                                params.append(val[0])  # min
                                params.append(val[1])  # max
                    else:
                        # 如果值不是字典，则使用默认的等于操作
                        where_conditions.append(f"{key} = ?")
                        params.append(value)
            
            where_clause = " AND ".join(where_conditions)
            
            # 查询数据库
            cursor.execute(f"""
                SELECT id, content, memory_type, conversation_id, timestamp, 
                       importance, decay_factor, source_agent, vector_embedding, 
                       is_abstracted, abstracted_from, metadata
                FROM memories
                WHERE {where_clause}
                ORDER BY importance DESC, timestamp DESC
                LIMIT ?
            """, params + [limit])
            
            rows = cursor.fetchall()
            memories = []
            
            for row in rows:
                memory_dict = dict(row)
                timestamp = datetime.fromisoformat(memory_dict['timestamp'])
                
                # 解析embedding（如果存在）
                embedding = None
                if memory_dict['vector_embedding']:
                    try:
                        embedding = json.loads(memory_dict['vector_embedding'].decode('utf-8'))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        logger.warning(f"Could not decode embedding for memory {memory_dict['id']}")
                
                # 解析abstracted_from（JSON格式）
                abstracted_from = []
                if memory_dict['abstracted_from']:
                    try:
                        abstracted_from = json.loads(memory_dict['abstracted_from'])
                    except json.JSONDecodeError:
                        logger.warning(f"Could not decode abstracted_from for memory {memory_dict['id']}")
                
                memory_entry = MemoryEntry(
                    id=memory_dict['id'],
                    content=memory_dict['content'],
                    memory_type=memory_dict['memory_type'],
                    conversation_id=memory_dict.get('conversation_id'),
                    timestamp=timestamp,
                    importance=memory_dict['importance'],
                    decay_factor=memory_dict['decay_factor'],
                    source_agent=memory_dict['source_agent'],
                    vector_embedding=embedding,
                    is_abstracted=bool(memory_dict['is_abstracted']),
                    abstracted_from=abstracted_from,
                    metadata=memory_dict['metadata'],  # 从其他地方获取或预留
                )
                
                memories.append(memory_entry)
                
            return memories
            
        except sqlite3.Error as e:
            logger.error(f"Error in data search: {str(e)}")
            return []

    def search_memories(
        self,
        query_embedding: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        搜索记忆，结合语义相似度查询和业务查询
        
        Args:
            query_embedding: 查询文本（用于语义相似度搜索），SQLite无法直接处理，返回空结果
            filters: 自定义过滤条件字典，支持更复杂的业务查询
            
        Returns:
            匹配的记忆条目列表
        """
        # 如果请求了向量搜索，SQLite无法处理，所以返回空列表
        # 实际应用中，这个方法会被HybridStorage处理
        if query_embedding and not filters:
            return []
        
        # 只使用业务过滤条件进行查询
        return self.data_search(filters=filters)

    def update_memory(self, memory_entry: MemoryEntry) -> bool:
        """
        更新SQLite数据库中的记忆
        
        Args:
            memory_entry: MemoryEntry对象，包含要更新的信息
                         id字段用于定位，其他字段为None表示不更新
            
        Returns:
            是否更新成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 提取memory_entry中的各个字段
            memory_id = memory_entry.id
            content = memory_entry.content if memory_entry.content is not None else None
            importance = memory_entry.importance if memory_entry.importance is not None else None
            embedding = memory_entry.vector_embedding if memory_entry.vector_embedding is not None else None
            metadata = memory_entry.metadata if memory_entry.metadata is not None else None
            conversation_id = memory_entry.conversation_id if memory_entry.conversation_id is not None else None
            source_agent = memory_entry.source_agent if memory_entry.source_agent is not None else None
            memory_type = memory_entry.memory_type if memory_entry.memory_type is not None else None
            decay_factor = memory_entry.decay_factor if memory_entry.decay_factor is not None else None
            is_abstracted = memory_entry.is_abstracted if memory_entry.is_abstracted is not None else None
            abstracted_from = memory_entry.abstracted_from if memory_entry.abstracted_from is not None else None
            
            updates = []
            params = []
            
            if content is not None:
                updates.append("content = ?")
                params.append(content)
                
            if importance is not None:
                updates.append("importance = ?")
                params.append(importance)
                
            if embedding is not None:
                embedding_blob = json.dumps(embedding).encode('utf-8')
                updates.append("vector_embedding = ?")
                params.append(embedding_blob)
            
            if metadata is not None:
                metadata_json = json.dumps(metadata).encode('utf-8')
                updates.append("metadata = ?")
                params.append(metadata_json)
            
            if conversation_id is not None:
                updates.append("conversation_id = ?")
                params.append(conversation_id)
            
            if source_agent is not None:
                updates.append("source_agent = ?")
                params.append(source_agent)
            
            if memory_type is not None:
                updates.append("memory_type = ?")
                params.append(memory_type)
            
            if decay_factor is not None:
                updates.append("decay_factor = ?")
                params.append(decay_factor)
            
            if is_abstracted is not None:
                updates.append("is_abstracted = ?")
                params.append(is_abstracted)
            
            if abstracted_from is not None:
                abstracted_from_json = json.dumps(abstracted_from)
                updates.append("abstracted_from = ?")
                params.append(abstracted_from_json)
            
            if not updates:
                return True  # 没有要更新的字段，认为更新成功
            
            # 添加ID参数
            params.append(memory_id)
            
            query = f"UPDATE memories SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, params)
            
            conn.commit()
            
            # 检查是否有行被更新
            return cursor.rowcount > 0
            
        except sqlite3.Error as e:
            logger.error(f"Error updating memory {memory_id}: {str(e)}")
            conn.rollback()
            return False

    def delete_memory(self, memory_id: str) -> bool:
        """
        从SQLite数据库删除记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            是否删除成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 删除记忆及其关联数据
            cursor.execute("DELETE FROM memory_agents WHERE memory_id = ?", (memory_id,))
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            
            conn.commit()
            return cursor.rowcount > 0
            
        except sqlite3.Error as e:
            logger.error(f"Error deleting memory {memory_id}: {str(e)}")
            conn.rollback()
            return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        获取SQLite数据库存储统计信息
        
        Returns:
            包含存储统计信息的字典
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 获取记忆总数
            cursor.execute("SELECT COUNT(*) FROM memories")
            total_memories = cursor.fetchone()[0]
            
            # 获取最早和最新的记忆时间
            cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM memories")
            min_max_time = cursor.fetchone()
            oldest_timestamp = min_max_time[0]
            newest_timestamp = min_max_time[1]
            
            # 获取平均重要性
            cursor.execute("SELECT AVG(importance) FROM memories")
            avg_importance = cursor.fetchone()[0]
            
            # 获取按类型分类的记忆数量
            cursor.execute("SELECT memory_type, COUNT(*) FROM memories GROUP BY memory_type")
            type_counts = dict(cursor.fetchall())
            
            return {
                "total_memories": total_memories,
                "oldest_timestamp": oldest_timestamp,
                "newest_timestamp": newest_timestamp,
                "average_importance": avg_importance,
                "memory_types": type_counts
            }
            
        except sqlite3.Error as e:
            logger.error(f"Error getting storage stats: {str(e)}")
            return {}

# 导入Qdrant客户端
try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, VectorParams, models
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

class QdrantConnectionManager:
    """Qdrant连接管理器 - 防止重复连接和初始化"""
    _instances = {}  # key: (url, collection_name) -> QdrantStorage instance
    _lock = threading.Lock()
    
    @classmethod
    def get_instance(
        cls, 
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = "hello_agents_memory",
        vector_size: int = 384,
        distance: str = "cosine",
        timeout: int = 30,
        **kwargs
    ) -> 'QdrantStorage':
        """获取或创建Qdrant实例（单例模式）"""
        # 创建唯一键
        key = (url or "local", collection_name)
        
        if key not in cls._instances:
            with cls._lock:
                # 双重检查锁定
                if key not in cls._instances:
                    logger.debug(f"🔄 创建新的Qdrant连接: {collection_name}")
                    cls._instances[key] = QdrantStorage(
                        url=url,
                        api_key=api_key,
                        collection_name=collection_name,
                        vector_size=vector_size,
                        distance=distance,
                        timeout=timeout,
                        **kwargs
                    )
                else:
                    logger.debug(f"♻️ 复用现有Qdrant连接: {collection_name}")
        else:
            logger.debug(f"♻️ 复用现有Qdrant连接: {collection_name}")
            
        return cls._instances[key]

class QdrantStorage(MemoryStorage):
    """
    Qdrant存储实现，用于向量相似度搜索
    """
    
    def __init__(
        self, 
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = "hello_agents_memory",
        vector_size: int = 1024,
        distance: str = "cosine",
        timeout: int = 30,
        embedding_model: Optional[Callable[[str], List[float]]] = None,
        **kwargs
    ):
        """
        初始化Qdrant存储 (支持云API)
        
        Args:
            url: Qdrant云服务URL (如果为None则使用本地)
            api_key: Qdrant云服务API密钥
            collection_name: 集合名称
            vector_size: 向量维度
            distance: 距离度量方式 (cosine, dot, euclidean)
            timeout: 连接超时时间
            embedding_model: 嵌入模型函数，将文本转换为向量
        """
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client未安装。请运行: pip install qdrant-client"
            )
        
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.timeout = timeout
        self.embedding_model = embedding_model  # 添加embedding_model属性
        
        # HNSW/Query params via env
        try:
            self.hnsw_m = int(os.getenv("QDRANT_HNSW_M", "32"))
        except Exception:
            self.hnsw_m = 32
        try:
            self.hnsw_ef_construct = int(os.getenv("QDRANT_HNSW_EF_CONSTRUCT", "256"))
        except Exception:
            self.hnsw_ef_construct = 256
        try:
            self.search_ef = int(os.getenv("QDRANT_SEARCH_EF", "128"))
        except Exception:
            self.search_ef = 128
        self.search_exact = os.getenv("QDRANT_SEARCH_EXACT", "0") == "1"
        
        # 距离度量映射
        distance_map = {
            "cosine": Distance.COSINE,
            "dot": Distance.DOT,
            "euclidean": Distance.EUCLID,
        }
        self.distance = distance_map.get(distance.lower(), Distance.COSINE)
        
        # 初始化客户端
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """初始化Qdrant客户端和集合"""
        try:
            # 根据配置创建客户端连接
            if self.url and self.api_key:
                # 使用云服务API
                self.client = QdrantClient(
                    url=self.url,
                    api_key=self.api_key,
                    timeout=self.timeout
                )
                logger.info(f"✅ 成功连接到Qdrant云服务: {self.url}")
            elif self.url:
                # 使用自定义URL（无API密钥）
                self.client = QdrantClient(
                    url=self.url,
                    timeout=self.timeout
                )
                logger.info(f"✅ 成功连接到Qdrant服务: {self.url}")
            else:
                # 使用本地服务（默认）
                self.client = QdrantClient(
                    host="localhost",
                    port=6333,
                    timeout=self.timeout
                )
                logger.info("✅ 成功连接到本地Qdrant服务: localhost:6333")
            
            # 检查连接
            collections = self.client.get_collections()
            
            # 创建或获取集合
            self._ensure_collection()
            
        except Exception as e:
            logger.error(f"❌ Qdrant连接失败: {e}")
            if not self.url:
                logger.info("💡 本地连接失败，可以考虑使用Qdrant云服务")
                logger.info("💡 或启动本地服务: docker run -p 6333:6333 qdrant/qdrant")
            else:
                logger.info("💡 请检查URL和API密钥是否正确")
            raise
    
    def _ensure_collection(self):
        """确保集合存在，不存在则创建"""
        try:
            # 检查集合是否存在
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                # 创建新集合
                hnsw_cfg = None
                try:
                    hnsw_cfg = models.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct)
                except Exception:
                    hnsw_cfg = None
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=self.distance
                    ),
                    hnsw_config=hnsw_cfg
                )
                logger.info(f"✅ 创建Qdrant集合: {self.collection_name}")
            else:
                logger.info(f"✅ 使用现有Qdrant集合: {self.collection_name}")
                # 尝试更新 HNSW 配置
                try:
                    self.client.update_collection(
                        collection_name=self.collection_name,
                        hnsw_config=models.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct)
                    )
                except Exception as ie:
                    logger.debug(f"跳过更新HNSW配置: {ie}")
            # 确保必要的payload索引
            self._ensure_payload_indexes()
                
        except Exception as e:
            logger.error(f"❌ 集合初始化失败: {e}")
            raise
    
    def _ensure_payload_indexes(self):
        """为常用过滤字段创建payload索引"""
        try:
            index_fields = [
                ("timestamp", models.PayloadSchemaType.DATETIME),   # 对应SQLite的timestamp
                ("source_agent", models.PayloadSchemaType.KEYWORD), # 对应SQLite的source_agent
                ("conversation_id", models.PayloadSchemaType.KEYWORD), # 对应SQLite的conversation_id
            ]
            
            for field_name, schema_type in index_fields:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema_type,
                    )
                    logger.debug(f"✅ Payload索引创建成功: {field_name}")
                except Exception as ie:
                    # 索引已存在会报错，忽略
                    logger.debug(f"索引 {field_name} 已存在或创建失败: {ie}")
        except Exception as e:
            logger.error(f"创建payload索引时出错: {e}")

    def add_memory(
        self,
        memory_entry: MemoryEntry
    ) -> str:
        """
        添加记忆到Qdrant存储

        Args:
            memory_entry: MemoryEntry对象
            
        Returns:
            添加的记忆条目的ID，失败时返回空字符串
        """
        # 提取memory_entry中的各个属性
        memory_id = memory_entry.id
        content = memory_entry.content
        category = memory_entry.memory_type
        timestamp = memory_entry.timestamp
        importance = memory_entry.importance
        embedding = memory_entry.vector_embedding
        metadata = memory_entry.metadata

        # 如果没有提供embedding且有嵌入模型，则计算embedding
        if embedding is None and self.embedding_model is not None:
            embedding = self.embedding_model(content)

        # 验证embedding是否可用
        if embedding is None:
            raise ValueError("Qdrant存储需要embedding参数，可以通过提供embedding参数或设置embedding_model来生成embedding")

        try:
            # 将时间戳转换为ISO格式字符串
            timestamp_str = timestamp.isoformat() if timestamp else datetime.now().isoformat()

            # 准备payload数据
            payload = {
                "content": content,
                "category": category,
                "timestamp": timestamp_str,
                "importance": importance,
                "metadata": metadata or {}
            }

            # 添加记忆到Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=memory_id,
                        vector=embedding,
                        payload=payload
                    )
                ]
            )

            logger.debug(f"Memory added successfully to Qdrant: {memory_id}")
            return memory_id
        except Exception as e:
            logger.error(f"Error adding memory to Qdrant: {str(e)}")
            return ""

    def get_memory(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        获取单个记忆
        """
        try:
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[memory_id],
                with_payload=True,
                with_vectors=True
            )

            if not records:
                return None

            record = records[0]
            payload = record.payload
            vector = record.vector

            # 解析时间戳
            timestamp_str = payload.get("timestamp")
            timestamp = datetime.fromisoformat(timestamp_str) if timestamp_str else datetime.now()

            # 创建MemoryEntry对象
            memory_entry = MemoryEntry(
                id=record.id,
                content=payload.get("content", ""),
                memory_type=payload.get("category", "long_term"),
                timestamp=timestamp,
                importance=payload.get("importance", 1.0),
                vector_embedding=vector,
                metadata=payload.get("metadata", {}),
                conversation_id=payload.get("conversation_id")
            )

            return memory_entry
        except Exception as e:
            logger.error(f"Error retrieving memory from Qdrant: {str(e)}")
            return None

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
        if not query_embedding:
            return []

        return self.vector_search(query_text=query_embedding, filters=filters)

    def vector_search(
        self,
        query_text: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        向量搜索方法，使用嵌入向量进行语义相似度搜索
        
        Args:
            query_text: 查询文本（用于生成查询向量）
            limit: 返回结果数量限制
            filters: 自定义过滤条件字典，支持更复杂的业务查询
            
        Returns:
            匹配的记忆条目列表
        """
        # 使用embedding_model将查询文本转换为向量
        if self.embedding_model is None:
            logger.warning("embedding_model未设置，无法进行向量搜索")
            return []
        
        try:
            # 将查询文本转换为向量
            query_vector = self.embedding_model(query_text)
            
            # 检查向量维度是否正确
            if len(query_vector) != self.vector_size:
                logger.error(f"❌ 查询向量维度错误: 期望{self.vector_size}, 实际{len(query_vector)}")
                return []
            
            # 构建搜索条件
            query_filter = None
            if filters:
                query_filter = self._build_qdrant_filter(filters)
            
            # 搜索参数
            search_params = None
            try:
                search_params = models.SearchParams(hnsw_ef=self.search_ef, exact=self.search_exact)
            except Exception:
                search_params = None

            # 兼容新旧 qdrant-client API
            # 1.16.0+ 使用 query_points(), <1.16.0 使用 search()
            try:
                # 尝试新API (qdrant-client >= 1.16.0)
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=True,
                    search_params=search_params
                )
                search_result = response.points
            except AttributeError:
                # 回退到旧API (qdrant-client < 1.16.0)
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=True,
                    search_params=search_params
                )

            memory_entries = []
            for hit in search_result:
                payload = hit.payload
                timestamp_str = payload.get("timestamp")
                timestamp = datetime.fromisoformat(timestamp_str) if timestamp_str else datetime.now()
                
                memory_entry = MemoryEntry(
                    id=hit.id,
                    content=payload.get("content", ""),
                    memory_type=payload.get("category", "long_term"),
                    timestamp=timestamp,
                    importance=payload.get("importance", 1.0),
                    vector_embedding=hit.vector,
                    metadata=payload.get("metadata", {}),
                    conversation_id=payload.get("conversation_id")
                )
                
                memory_entries.append(memory_entry)

            logger.debug(f"🔍 Qdrant搜索返回 {len(memory_entries)} 个结果")
            return memory_entries
        except Exception as e:
            logger.error(f"Error during vector search: {str(e)}")
            return []

    def _build_qdrant_filter(self, filters: Dict[str, Any]) -> models.Filter:
        """
        将Python字典转换为Qdrant Filter对象
        """
        conditions = []
        for key, value in filters.items():
            if isinstance(value, dict):
                # 处理带操作符的复杂条件
                for op, val in value.items():
                    if op == "gt":  # 大于
                        conditions.append(models.FieldCondition(key=key, range=models.Range(gt=val)))
                    elif op == "lt":  # 小于
                        conditions.append(models.FieldCondition(key=key, range=models.Range(lt=val)))
                    elif op == "gte":  # 大于等于
                        conditions.append(models.FieldCondition(key=key, range=models.Range(gte=val)))
                    elif op == "lte":  # 小于等于
                        conditions.append(models.FieldCondition(key=key, range=models.Range(lte=val)))
                    elif op == "ne":  # 不等于
                        conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=val)))
                    elif op == "in":  # 在某个列表中
                        conditions.append(models.FieldCondition(key=key, match=models.MatchAny(any=val)))
                    elif op == "like":  # 模糊匹配
                        # Qdrant中使用match来处理字符串匹配
                        conditions.append(models.FieldCondition(key=key, match=models.MatchText(text=val)))
                    elif op == "between":  # 在某个范围内
                        conditions.append(models.FieldCondition(key=key, range=models.Range(gte=val[0], lte=val[1])))
            else:
                # 处理简单相等条件
                if isinstance(value, (str, int, float, bool)):
                    conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
                elif isinstance(value, list):
                    # 处理列表类型的值，使用MatchAny
                    conditions.append(models.FieldCondition(key=key, match=models.MatchAny(any=value)))
                else:
                    # 对于其他类型的值，尝试转换为字符串进行匹配
                    str_val = str(value)
                    conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=str_val)))

        return models.Filter(must=conditions if conditions else [])

    def update_memory(self, memory_entry: MemoryEntry) -> bool:
        """
        更新Qdrant存储中的记忆（支持部分更新）
        
        Args:
            memory_entry: MemoryEntry对象，包含要更新的信息
                         字段为None表示不更新该字段
            
        Returns:
            是否更新成功
        """
        try:
            # 首先获取原有的记忆记录
            existing_record = self.get_memory(memory_entry.id)
            if existing_record is None:
                logger.warning(f"Memory with id {memory_entry.id} does not exist, cannot update.")
                return False

            # 如果没有向量嵌入且有嵌入模型，且内容有变化，则生成新向量
            if memory_entry.vector_embedding is None and memory_entry.content is not None and self.embedding_model is not None:
                # 只有当内容发生变化时才重新生成向量
                if memory_entry.content != existing_record.content:
                    memory_entry.vector_embedding = self.embedding_model(memory_entry.content)
            
            # 如果传入的字段不是None，则使用新值；否则保留原有值
            updated_content = memory_entry.content if memory_entry.content is not None else existing_record.content
            updated_category = memory_entry.memory_type if memory_entry.memory_type is not None else existing_record.memory_type
            updated_timestamp = memory_entry.timestamp if memory_entry.timestamp is not None else existing_record.timestamp
            updated_importance = memory_entry.importance if memory_entry.importance is not None else existing_record.importance
            updated_metadata = memory_entry.metadata if memory_entry.metadata is not None else existing_record.metadata
            updated_conversation_id = memory_entry.conversation_id if memory_entry.conversation_id is not None else existing_record.conversation_id
            updated_source_agent = memory_entry.source_agent if memory_entry.source_agent is not None else existing_record.source_agent
            updated_is_abstracted = memory_entry.is_abstracted if memory_entry.is_abstracted is not None else existing_record.is_abstracted
            updated_abstracted_from = memory_entry.abstracted_from if memory_entry.abstracted_from is not None else existing_record.abstracted_from
            
            # 使用传入的向量，如果为None则使用原有向量
            updated_vector = memory_entry.vector_embedding if memory_entry.vector_embedding is not None else existing_record.vector_embedding
            
            if updated_vector is None:
                raise ValueError("更新记忆需要有效的向量嵌入")

            # 删除现有记录
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=[memory_entry.id])
            )
            
            # 重新添加更新后的记录
            timestamp_str = updated_timestamp.isoformat() if updated_timestamp else datetime.now().isoformat()
            
            payload = {
                "content": updated_content,
                "category": updated_category,
                "timestamp": timestamp_str,
                "importance": updated_importance,
                "metadata": updated_metadata or {}
            }
            
            if updated_conversation_id:
                payload["conversation_id"] = updated_conversation_id
            if updated_source_agent:
                payload["source_agent"] = updated_source_agent
            if updated_is_abstracted is not None:
                payload["is_abstracted"] = updated_is_abstracted
            if updated_abstracted_from:
                payload["abstracted_from"] = updated_abstracted_from
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=memory_entry.id,
                        vector=updated_vector,
                        payload=payload
                    )
                ]
            )
            
            logger.debug(f"Memory updated successfully in Qdrant: {memory_entry.id}")
            return True
        except Exception as e:
            logger.error(f"Error updating memory in Qdrant: {str(e)}")
            return False

    def delete_memory(self, memory_id: str) -> bool:
        """
        删除记忆
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=[memory_id])
            )
            
            logger.debug(f"Memory deleted successfully from Qdrant: {memory_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting memory from Qdrant: {str(e)}")
            return False

    def get_storage_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息
        """
        try:
            collection_info = self.client.get_collection(collection_name=self.collection_name)
            
            return {
                "count": collection_info.points_count,
                "storage_type": "qdrant",
                "host": self.url or "localhost",
                "collection": self.collection_name,
                "vector_size": self.vector_size,
                "distance": str(self.distance),
                "has_embedding_model": self.embedding_model is not None
            }
        except Exception as e:
            logger.error(f"Error getting storage stats: {str(e)}")
            return {}


class HybridStorage(MemoryStorage):
    """
    混合存储类，结合SQLite的业务查询能力和Qdrant的向量检索能力
    """
    
    def __init__(self, sqlite_storage: SQLiteStorage, qdrant_storage: QdrantStorage):
        """
        初始化混合存储
        
        Args:
            sqlite_storage: SQLite存储实例，负责业务查询
            qdrant_storage: Qdrant存储实例，负责向量检索
        """
        self.sqlite_storage = sqlite_storage
        self.qdrant_storage = qdrant_storage
    
    def add_memory(
        self,
        memory_entry: MemoryEntry
    ) -> str:
        """
        同时添加记忆到SQLite和Qdrant存储
        """
        # 添加到SQLite存储
        sqlite_result = self.sqlite_storage.add_memory(memory_entry)
        
        # 添加到Qdrant存储
        qdrant_result = self.qdrant_storage.add_memory(memory_entry)
        
        # 如果两个存储都成功，返回memory_entry的ID；否则返回空字符串
        if sqlite_result and qdrant_result:
            return memory_entry.id
        else:
            return ""
    
    def get_memory(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        从SQLite获取记忆详情
        """
        return self.sqlite_storage.get_memory(memory_id)
    
    def search_memories(
        self,
        query_embedding: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        混合搜索：先从data_search得到的memory列表中提取id，然后根据id构建filter进行vector_search
        """
        # 如果同时提供了query_embedding和filters，则先用filters进行初步过滤
        if query_embedding and filters:
            # 先使用SQLite进行业务过滤，获得初步结果
            filtered_memories = self.sqlite_storage.data_search(filters=filters)
            
            # 如果没有过滤出任何结果，则直接返回
            if not filtered_memories:
                return []
            
            # 从过滤后的结果中提取ID列表
            filtered_memory_ids = [memory.id for memory in filtered_memories]
            
            # 构建ID过滤器，用于在Qdrant中进一步搜索
            id_filter = {"id": {"in": filtered_memory_ids}}
            
            # 使用Qdrant对过滤后的ID集合进行向量搜索
            vector_results = self.qdrant_storage.vector_search(
                query_text=query_embedding,
                filters=id_filter
            )
            
            # 将SQLite和Qdrant的结果合并去重
            unique_results = {}
            for memory in filtered_memories + vector_results:
                if memory.id not in unique_results:
                    unique_results[memory.id] = memory
        
            # 按重要性排序并返回
            sorted_results = sorted(unique_results.values(), key=lambda x: x.importance, reverse=True)
            return sorted_results[:20]  # 默认返回前20个结果
        
        # 如果只提供了query_embedding，使用Qdrant进行向量搜索
        elif query_embedding:
            vector_results = self.qdrant_storage.vector_search(
                query_text=query_embedding
            )
            return vector_results
        
        # 如果只提供了filters，使用SQLite进行业务查询
        elif filters:
            business_results = self.sqlite_storage.data_search(
                filters=filters
            )
            return business_results
        
        # 如果都没有提供，返回空列表
        else:
            return []
    
    def update_memory(
        self,
        memory_entry: MemoryEntry
    ) -> bool:
        """
        同时更新SQLite和Qdrant中的记忆
        """
        sqlite_result = self.sqlite_storage.update_memory(memory_entry)
        qdrant_result = self.qdrant_storage.update_memory(memory_entry)
        
        return sqlite_result and qdrant_result
    
    def delete_memory(self, memory_id: str) -> bool:
        """
        同时从SQLite和Qdrant中删除记忆
        """
        sqlite_result = self.sqlite_storage.delete_memory(memory_id)
        qdrant_result = self.qdrant_storage.delete_memory(memory_id)
        
        return sqlite_result and qdrant_result
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        获取混合存储的统计信息
        """
        sqlite_stats = self.sqlite_storage.get_storage_stats()
        qdrant_stats = self.qdrant_storage.get_storage_stats()
        
        return {
            "sqlite_stats": sqlite_stats,
            "qdrant_stats": qdrant_stats,
            "combined": {
                "total_memories": sqlite_stats.get("total_memories", 0) + qdrant_stats.get("count", 0),
                "storage_type": "hybrid"
            }
        }