"""
智能简历筛选系统 - 记忆模块基础抽象类
参考 EasyAgent 学习版 memory 模块设计

记忆系统分为两类：
1. 工作记忆 (WorkingMemory) - 短期记忆，存储单次任务的上下文
2. 语义记忆 (SemanticMemory) - 长期记忆，存储 HR偏好、市场需求等持久化知识
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseMemory(ABC):
    """
    工作记忆基类
    用于存储单次筛选任务的中间状态（临时性、易失性）
    """
    
    @abstractmethod
    def add(self, key: str, value: Any) -> None:
        """添加记忆项"""
        pass
    
    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """获取记忆项"""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """删除记忆项"""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """清空所有记忆"""
        pass
    
    @abstractmethod
    def summary(self) -> str:
        """生成记忆摘要（用于 Prompt）"""
        pass


class SemanticMemory(ABC):
    """
    语义记忆基类
    用于存储持久化的结构化知识（HR偏好、市场需求等）
    """
    
    @abstractmethod
    def store_hr_preference(self, hr_id: str, job_type_id: int, preference: Dict[str, Any]) -> None:
        """存储 HR偏好"""
        pass
    
    @abstractmethod
    def load_hr_preference(self, hr_id: str, job_type_id: int) -> Optional[Dict[str, Any]]:
        """加载 HR偏好"""
        pass
    
    @abstractmethod
    def store_market_demand(self, job_type_id: int, demand: Dict[str, Any]) -> None:
        """存储市场需求"""
        pass
    
    @abstractmethod
    def load_market_demand(self, job_type_id: int) -> Optional[Dict[str, Any]]:
        """加载市场需求"""
        pass
    
    @abstractmethod
    def get_fused_preference(self, hr_id: Optional[str], job_type_id: int) -> Dict[str, Any]:
        """获取融合偏好（HR 个人 + 市场需求）"""
        pass
