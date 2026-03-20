"""异常体系"""

class EasyAgentException(Exception):
    """EasyAgent基础异常类"""
    pass

class LLMException(EasyAgentException):
    """LLM相关异常"""
    pass

class AgentException(EasyAgentException):
    """Agent相关异常"""
    pass

class ConfigException(EasyAgentException):
    """配置相关异常"""
    pass

class ToolException(EasyAgentException):
    """工具相关异常"""
    pass
