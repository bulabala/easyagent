from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime

from .base import ContextPacket, PacketType
from .token_counter import TokenCounter
from memorys.memory_manager import MemoryManager
from rag.manager import RagManager
from history_manager import HistoryManager


class InfoProvider(ABC):
    """信息提供者抽象基类
    
    定义统一的接口，用于从不同来源收集信息。
    """
    
    def __init__(self, name: str, token_counter: Optional[TokenCounter] = None):
        """
        初始化信息提供者
        
        Args:
            name: 提供者名称
            token_counter: Token计数器
        """
        self.name = name
        self.token_counter = token_counter or TokenCounter()
    
    @abstractmethod
    def get_info(self, query: str, **kwargs) -> List[ContextPacket]:
        """获取信息
        
        Args:
            query: 查询文本
            **kwargs: 额外参数
            
        Returns:
            信息包列表
        """
        pass


class HistoryProvider(InfoProvider):
    """历史对话提供者
    
    从历史对话管理器中获取信息。
    """
    
    def __init__(self, history_manager: HistoryManager, token_counter: Optional[TokenCounter] = None):
        """
        初始化历史对话提供者
        
        Args:
            history_manager: 历史对话管理器
            token_counter: Token计数器
        """
        super().__init__("history", token_counter)
        self.history_manager = history_manager
    
    def get_info(self, query: str, limit: int = 5) -> List[ContextPacket]:
        """
        获取历史对话信息
        
        Args:
            query: 查询文本（可选，用于过滤）
            limit: 限制返回的历史消息数量
            
        Returns:
            历史对话信息包列表
        """
        try:
            # 获取历史消息
            history_messages = self.history_manager.get_history()
            
            # 如果有查询文本，可以在这里添加过滤逻辑
            # 目前简单地返回最近的几条消息
            recent_messages = history_messages[-limit:] if limit > 0 else history_messages
            
            # 将历史消息转换为ContextPacket
            packets = []
            for msg in recent_messages:
                content = f"[{msg.role}] {msg.content}"
                packet = ContextPacket(
                    content=content,
                    timestamp=datetime.now(),
                    token_count=self.token_counter.count_tokens(content),
                    packet_type=PacketType.FULL_CONTENT,
                    relevance_score=0.5,  # 历史相关性中等
                    metadata={"type": "history", "source": "history_manager"},
                    retrieval_tool=None,
                    retrieval_params=None
                )
                packets.append(packet)
            
            return packets
        except Exception as e:
            print(f"HistoryProvider 获取信息失败: {e}")
            return []


class MemoryProvider(InfoProvider):
    """记忆提供者
    
    从记忆管理器中检索信息。
    """
    
    def __init__(self, memory_manager: MemoryManager, token_counter: Optional[TokenCounter] = None):
        """
        初始化记忆提供者
        
        Args:
            memory_manager: 记忆管理器
            token_counter: Token计数器
        """
        super().__init__("memory", token_counter)
        self.memory_manager = memory_manager
    
    def get_info(self, query: str, category: str = "long_term", limit: int = 5, threshold: float = 0.5) -> List[ContextPacket]:
        """
        从记忆中检索信息
        
        Args:
            query: 查询文本
            category: 记忆类别
            limit: 限制返回的记忆数量
            threshold: 相似度阈值
            
        Returns:
            记忆信息包列表
        """
        try:
            # 调用记忆管理器的搜索方法
            memories = self.memory_manager.search_memories_by_text(
                text=query,
                category=category,
                limit=limit,
                threshold=threshold
            )
            
            # 将记忆转换为ContextPacket
            packets = []
            for memory in memories:
                content = memory.content
                packet = ContextPacket(
                    content=content,
                    timestamp=datetime.now(),
                    token_count=self.token_counter.count_tokens(content),
                    packet_type=PacketType.FULL_CONTENT,
                    relevance_score=memory.importance,  # 使用记忆的重要性作为相关性分数
                    metadata={
                        "type": "memory",
                        "source": "memory_manager",
                        "memory_id": memory.id,
                        "category": category
                    },
                    retrieval_tool=None,
                    retrieval_params=None
                )
                packets.append(packet)
            
            return packets
        except Exception as e:
            print(f"MemoryProvider 获取信息失败: {e}")
            return []


class FileSystemProvider(InfoProvider):
    """文件系统提供者
    
    提供文件系统元数据（引用），不加载文件内容。
    """
    
    def __init__(self, terminal_tool, workspace_path: str, token_counter: Optional[TokenCounter] = None):
        """
        初始化文件系统提供者
        
        Args:
            terminal_tool: 终端工具
            workspace_path: 工作目录路径
            token_counter: Token计数器
        """
        super().__init__("filesystem", token_counter)
        self.terminal = terminal_tool
        self.workspace = workspace_path
    
    def get_info(self, query: str, limit: int = 10) -> List[ContextPacket]:
        """
        获取文件系统信息
        
        Args:
            query: 查询文本（可选，用于智能选择命令）
            limit: 限制返回的文件数量
            
        Returns:
            文件系统信息包列表（引用类型）
        """
        try:
            # 根据查询智能选择命令
            # 简化示例：总是列出当前目录结构
            cmd = f"ls -la {self.workspace} | head -{limit}"
            result = self.terminal.run({"command": cmd})
            
            # 将结果包装为引用packet
            packet = ContextPacket(
                content=f"文件列表（工作区：{self.workspace}）:\n{result}",
                timestamp=datetime.now(),
                token_count=self.token_counter.count_tokens(result),
                packet_type=PacketType.REFERENCE,
                relevance_score=0.7,  # 可根据query计算相关性
                metadata={"type": "filesystem", "source": "terminal_tool"},
                retrieval_tool="terminal",
                retrieval_params={"command": "cat <file_path>"}  # 提示如何获取内容
            )
            return [packet]
        except Exception as e:
            print(f"FileSystemProvider 获取信息失败: {e}")
            return []


class RagProvider(InfoProvider):
    """RAG提供者
    
    从RAG系统中检索信息。
    """
    
    def __init__(self, rag_manager: RagManager, pipeline_id: str, token_counter: Optional[TokenCounter] = None):
        """
        初始化RAG提供者
        
        Args:
            rag_manager: RAG管理器
            pipeline_id: RAG管道ID
            token_counter: Token计数器
        """
        super().__init__("rag", token_counter)
        self.rag_manager = rag_manager
        self.pipeline_id = pipeline_id
    
    def get_info(self, query: str, top_k: int = 5) -> List[ContextPacket]:
        """
        从RAG系统检索信息
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            RAG信息包列表
        """
        try:
            # 调用RAG管理器的查询方法
            search_results = self.rag_manager.query(
                pipeline_id=self.pipeline_id,
                query_text=query,
                top_k=top_k
            )
            
            # 将搜索结果转换为ContextPacket
            packets = []
            for result in search_results.get("context", []):
                content = result
                packet = ContextPacket(
                    content=content,
                    timestamp=datetime.now(),
                    token_count=self.token_counter.count_tokens(content),
                    packet_type=PacketType.FULL_CONTENT,
                    relevance_score=0.8,  # RAG结果通常相关性较高
                    metadata={
                        "type": "rag",
                        "source": "rag_manager",
                        "pipeline_id": self.pipeline_id
                    },
                    retrieval_tool=None,
                    retrieval_params=None
                )
                packets.append(packet)
            
            return packets
        except Exception as e:
            print(f"RagProvider 获取信息失败: {e}")
            return []