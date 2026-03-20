"""
智能简历筛选系统 - 数据库模块初始化
"""
from .models import (
    Base,
    HRUser,
    JobType,
    ResumeMetadata,
    HRHardPreference,
    HRSemanticPreference,
    HRDimensionWeight,
    JobMarketDemand,
    HRBehavior,
    ScreeningTask
)
from .connection import db_manager, get_db_session, get_async_db_session

__all__ = [
    # 模型
    "Base",
    "HRUser",
    "JobType",
    "ResumeMetadata",
    "HRHardPreference",
    "HRSemanticPreference",
    "HRDimensionWeight",
    "JobMarketDemand",
    "HRBehavior",
    "ScreeningTask",
    
    # 连接管理
    "db_manager",
    "get_db_session",
    "get_async_db_session"
]
