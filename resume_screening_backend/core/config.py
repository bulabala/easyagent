"""
智能简历筛选系统 - 核心配置模块
基于 pydantic-settings 实现类型安全的配置管理
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator, model_validator
from typing import Optional
import os


class Settings(BaseSettings):
    """系统配置类"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # ==================== LLM 配置 ====================
    llm_model_id: str = Field(default="qwen3:8b", description="LLM 模型 ID")
    llm_api_key: str = Field(default="ollama", description="LLM API 密钥")
    llm_base_url: str = Field(default="http://localhost:11434/v1", description="LLM 服务地址")
    llm_embedding_model: str = Field(default="text-embedding-ada-002", description="嵌入模型")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0, description="LLM 温度参数")
    
    # ==================== 数据库配置 ====================
    sqlite_db_path: str = Field(default="./data/sqlite/resume_screening.db", description="SQLite 数据库路径")
    chroma_db_path: str = Field(default="./data/chroma_db", description="ChromaDB 数据路径")
    
    # ==================== 文件存储配置 ====================
    resume_storage_path: str = Field(default="./data/resumes", description="简历存储路径")
    cache_path: str = Field(default="./data/cache", description="缓存路径")
    upload_max_file_size: int = Field(default=10485760, description="上传文件最大大小 (字节)")
    
    # ==================== 邮件配置 ====================
    smtp_server: str = Field(default="smtp.qq.com", description="SMTP 服务器")
    smtp_port: int = Field(default=587, description="SMTP 端口")
    smtp_username: Optional[str] = Field(default=None, description="SMTP 用户名")
    smtp_password: Optional[str] = Field(default=None, description="SMTP 密码")
    smtp_from_email: Optional[str] = Field(default=None, description="发件人邮箱")
    smtp_use_tls: bool = Field(default=True, description="是否使用 TLS")
    
    # ==================== 系统配置 ====================
    project_name: str = Field(default="智能简历筛选系统", description="项目名称")
    debug: bool = Field(default=True, description="调试模式")
    secret_key: str = Field(default="dev-secret-key-not-for-production", description="密钥")
    api_prefix: str = Field(default="/api/v1", description="API 前缀")
    
    # ==================== HR 偏好推断配置 ====================
    inference_sample_size: int = Field(default=50, description="推断样本数量")
    time_decay_factor: float = Field(default=0.9, ge=0.0, le=1.0, description="时间衰减系数")
    fusion_hr_weight: float = Field(default=0.7, ge=0.0, le=1.0, description="HR 偏好融合权重")
    fusion_market_weight: float = Field(default=0.3, ge=0.0, le=1.0, description="市场需求融合权重")
    
    # ==================== 评分权重默认值 ====================
    default_semantic_match_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    default_memory_match_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    default_resume_quality_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    default_user_priority_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    
    @model_validator(mode='after')
    def validate_fusion_weights(self):
        """验证融合权重和为 1"""
        if abs(self.fusion_hr_weight + self.fusion_market_weight - 1.0) > 0.001:
            raise ValueError('Fusion weights must sum to 1.0')
        return self
    
    @property
    def dimension_weights(self) -> dict:
        """获取默认评分维度权重"""
        return {
            "semantic_match": self.default_semantic_match_weight,
            "memory_match": self.default_memory_match_weight,
            "resume_quality": self.default_resume_quality_weight,
            "user_priority": self.default_user_priority_weight
        }
    
    def ensure_directories(self):
        """确保所有必要的目录存在"""
        directories = [
            os.path.dirname(self.sqlite_db_path),
            self.chroma_db_path,
            self.resume_storage_path,
            self.cache_path
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)


# 全局配置实例
settings = Settings()


def get_settings() -> Settings:
    """获取配置实例（依赖注入用）"""
    return settings
