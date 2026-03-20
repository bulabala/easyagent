"""记忆工具

为HelloAgents框架提供记忆能力的工具实现。
可以作为工具添加到任何Agent中，让Agent具备记忆功能。
"""
from typing import Dict, Any, List
from ..memorys.memory_manager import MemoryManager
from ..memorys.memory import MemoryEntry
from .base import Tool, tool_action
import json


class MemoryTool(Tool):
    """记忆工具

    为Agent提供记忆功能：
    - 添加记忆
    - 检索相关记忆
    - 获取记忆摘要
    - 管理记忆生命周期
    """
    
    def __init__(self, memory_manager: MemoryManager = None):
        """
        初始化记忆工具
        
        Args:
            memory_manager: 记忆管理器实例，如果不提供则创建新的实例
        """
        super().__init__(
            name="memory_tool", 
            description="为Agent提供记忆功能的工具，支持添加、检索、更新和删除记忆", 
            expandable=True
        )
        
        self.memory_manager = memory_manager or MemoryManager()
    
    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行记忆工具的默认操作
        
        Args:
            parameters: 参数字典，应包含action键指定要执行的操作
            
        Returns:
            操作结果
        """
        action = parameters.get("action")
        if not action:
            return "错误：必须指定action参数"
        
        # 根据action参数调用相应的方法
        if action == "add":
            content = parameters.get("content")
            category = parameters.get("category", "long_term")
            extra = parameters.get("extra", {})
            return self._add_memory(content, category, extra)
        elif action == "search":
            query = parameters.get("query")
            category = parameters.get("category", "long_term")
            filters = parameters.get("filters", {})
            return self._search_memories(query, category, filters)
        elif action == "get_by_id":
            memory_id = parameters.get("memory_id")
            category = parameters.get("category", "long_term")
            return self._get_memory_by_id(memory_id, category)
        elif action == "update":
            memory_id = parameters.get("memory_id")
            category = parameters.get("category", "long_term")
            extra = parameters.get("extra", {})
            return self._update_memory(memory_id, category, extra)
        elif action == "delete":
            memory_id = parameters.get("memory_id")
            category = parameters.get("category", "long_term")
            return self._delete_memory(memory_id, category)
        else:
            return f"错误：不支持的操作 '{action}'"
    
    def get_parameters(self) -> List:
        """
        获取工具参数定义
        """
        from pydantic import Field
        from typing import Optional
        
        class MemoryToolParams:
            action: str = Field(..., description="要执行的操作：add, search, get_by_id, update, delete")
            content: Optional[str] = Field(None, description="记忆内容（添加时必需）")
            memory_id: Optional[str] = Field(None, description="记忆ID（更新/删除/获取时必需）")
            category: Optional[str] = Field("long_term", description="记忆类别：long_term 或 short_term")
            query: Optional[str] = Field(None, description="搜索查询文本（搜索时必需）")
            filters: Optional[Dict[str, Any]] = Field({}, description="搜索过滤条件")
            extra: Optional[Dict[str, Any]] = Field({}, description="额外参数")
        
        # 返回参数列表，这里简化为一个通用参数
        return []

    @tool_action("memory_add", "添加新记忆")
    def _add_memory(self, content: str, category: str = "long_term", extra: Dict[str, Any] = None) -> str:
        """
        添加记忆
        
        Args:
            content: 记忆内容
            category: 记忆类别 (long_term/short_term)
            extra: 额外参数字典
            
        Returns:
            操作结果
        """
        try:
            # 创建MemoryEntry实例
            from datetime import datetime
            import uuid
            memory_id = str(uuid.uuid4())
            
            memory_entry = MemoryEntry(
                id=memory_id,
                content=content,
                memory_type=category,
                timestamp=datetime.now(),
                importance=extra.get('importance', 1.0) if extra else 1.0,
                source_agent=extra.get('source_agent', 'default_agent') if extra else 'default_agent',
                metadata=extra.get('metadata', {}) if extra else {},
                conversation_id=extra.get('conversation_id') if extra else None
            )
            
            # 添加到记忆管理器
            success = self.memory_manager.add_memory(memory_entry)
            
            if success:
                return f"记忆添加成功，ID: {memory_id}"
            else:
                return f"记忆添加失败"
        except Exception as e:
            return f"添加记忆时发生错误: {str(e)}"
    
    @tool_action("memory_search", "检索记忆")
    def _search_memories(self, query: str, category: str = "long_term", filters: Dict[str, Any] = None) -> str:
        """
        检索相关记忆
        
        Args:
            query: 搜索查询文本
            category: 记忆类别
            filters: 过滤条件
            
        Returns:
            搜索结果
        """
        try:
            results = self.memory_manager.search_memories_by_text(
                text=query,
                category=category,
                filters=filters or {}
            )
            
            if not results:
                return "未找到匹配的记忆"
            
            # 格式化结果
            formatted_results = []
            for memory in results:
                formatted_results.append({
                    "id": memory.id,
                    "content": memory.content,
                    "importance": memory.importance,
                    "timestamp": memory.timestamp.isoformat() if memory.timestamp else None
                })
            
            return json.dumps(formatted_results, ensure_ascii=False, indent=2)
        except Exception as e:
            return f"检索记忆时发生错误: {str(e)}"
    
    @tool_action("memory_get_by_id", "根据ID获取记忆")
    def _get_memory_by_id(self, memory_id: str, category: str = "long_term") -> str:
        """
        根据ID获取记忆
        
        Args:
            memory_id: 记忆ID
            category: 记忆类别
            
        Returns:
            记忆详情
        """
        try:
            memory = self.memory_manager.get_memory_by_id(memory_id, category)
            if memory:
                result = {
                    "id": memory.id,
                    "content": memory.content,
                    "importance": memory.importance,
                    "timestamp": memory.timestamp.isoformat() if memory.timestamp else None,
                    "metadata": memory.metadata
                }
                return json.dumps(result, ensure_ascii=False, indent=2)
            else:
                return f"未找到ID为 {memory_id} 的记忆"
        except Exception as e:
            return f"获取记忆时发生错误: {str(e)}"
    
    @tool_action("memory_update", "更新记忆")
    def _update_memory(self, memory_id: str, category: str, extra: Dict[str, Any]) -> str:
        """
        更新记忆
        
        Args:
            memory_id: 记忆ID
            category: 记忆类别
            extra: 要更新的字段
            
        Returns:
            操作结果
        """
        try:
            success = self.memory_manager.update_memory(memory_id, category, extra)
            if success:
                return f"记忆 {memory_id} 更新成功"
            else:
                return f"记忆 {memory_id} 更新失败"
        except Exception as e:
            return f"更新记忆时发生错误: {str(e)}"
    
    @tool_action("memory_delete", "删除记忆")
    def _delete_memory(self, memory_id: str, category: str) -> str:
        """
        删除记忆
        
        Args:
            memory_id: 记忆ID
            category: 记忆类别
            
        Returns:
            操作结果
        """
        try:
            success = self.memory_manager.delete_memory(memory_id, category)
            if success:
                return f"记忆 {memory_id} 删除成功"
            else:
                return f"记忆 {memory_id} 删除失败"
        except Exception as e:
            return f"删除记忆时发生错误: {str(e)}"


def init_memory_tool(memory_manager: MemoryManager = None):
    """
    初始化记忆工具
    
    Args:
        memory_manager: 记忆管理器实例
    
    Returns:
        记忆工具实例
    """
    return MemoryTool(memory_manager=memory_manager)