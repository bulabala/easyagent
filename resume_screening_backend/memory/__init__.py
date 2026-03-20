"""
智能简历筛选系统 - 记忆模块初始化
"""
from .base import BaseMemory, SemanticMemory
from .working_memory import WorkingMemory
from .storage import SemanticMemoryStorage
from .inference import SemanticMemoryInference
from .service import ResumeSemanticMemoryService

__all__ = [
    # 基础抽象
    "BaseMemory",
    "SemanticMemory",
    
    # 工作记忆
    "WorkingMemory",
    
    # 语义记忆
    "SemanticMemoryStorage",
    "SemanticMemoryInference",
    "ResumeSemanticMemoryService"
]
