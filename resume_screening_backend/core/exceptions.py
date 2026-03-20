"""
智能简历筛选系统 - 异常体系模块
参考 EasyAgent 框架的异常模块设计

异常层级结构：
- ResumeScreeningException (根异常)
  - LLMException (LLM 调用异常)
  - ToolException (工具执行异常)
  - AgentException (智能体推理异常)
  - ConfigException (配置异常)
  - DatabaseException (数据库异常)
  - ValidationException (数据校验异常)
  - StorageException (文件存储异常)
"""
from typing import Optional, Any


class ResumeScreeningException(Exception):
    """
    智能简历筛选系统根异常类
    所有自定义异常的父类
    """
    
    def __init__(self, message: str, details: Optional[Any] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def to_dict(self) -> dict:
        """转换为字典格式（用于 API 响应）"""
        return {
            "error": self.__class__.__name__,
            "message": self.message,
            "details": self.details
        }


class LLMException(ResumeScreeningException):
    """
    LLM 调用异常
    场景：LLM API 调用失败、超时、返回格式错误等
    """
    pass


class ToolException(ResumeScreeningException):
    """
    工具执行异常
    场景：工具参数错误、执行失败、外部服务不可用等
    """
    pass


class AgentException(ResumeScreeningException):
    """
    智能体推理异常
    场景：ReAct 流程中断、Prompt 解析失败、记忆访问错误等
    """
    pass


class ConfigException(ResumeScreeningException):
    """
    配置异常
    场景：环境变量缺失、配置项无效、密钥未设置等
    """
    pass


class DatabaseException(ResumeScreeningException):
    """
    数据库异常
    场景：SQL 执行失败、连接错误、事务回滚等
    """
    pass


class ValidationException(ResumeScreeningException):
    """
    数据校验异常
    场景：数据格式错误、字段缺失、值超出范围等
    """
    pass


class StorageException(ResumeScreeningException):
    """
    文件存储异常
    场景：文件上传失败、路径不存在、磁盘空间不足等
    """
    pass


class NotFoundException(ResumeScreeningException):
    """
    资源未找到异常
    场景：简历 ID 不存在、任务 ID 无效、用户未找到等
    """
    pass


class ConflictException(ResumeScreeningException):
    """
    冲突异常
    场景：重复上传、数据已存在、并发修改等
    """
    pass
