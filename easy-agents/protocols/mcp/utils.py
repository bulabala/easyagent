"""
MCP 协议工具函数

提供上下文管理、消息解析等辅助功能。
这些函数主要用于处理 MCP 协议的数据结构。
"""

from typing import Dict, Any, List, Optional, Union
import json


def create_context(
    messages: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    resources: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    创建 MCP 上下文对象
    
    Args:
        messages: 消息列表
        tools: 工具列表
        resources: 资源列表
        metadata: 元数据
        
    Returns:
        上下文字典
        
    Example:
        >>> context = create_context(
        ...     messages=[{"role": "user", "content": "Hello"}],
        ...     tools=[{"name": "calculator", "description": "计算器"}]
        ... )
    """
    return {
        "messages": messages or [],
        "tools": tools or [],
        "resources": resources or [],
        "metadata": metadata or {}
    }


def parse_context(context: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    解析 MCP 上下文
    
    Args:
        context: 上下文字符串或字典
        
    Returns:
        解析后的上下文字典
        
    Raises:
        ValueError: 如果上下文格式无效
        
    Example:
        >>> context_str = '{"messages": [], "tools": []}'
        >>> parsed = parse_context(context_str)
    """
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON context: {e}")
    
    if not isinstance(context, dict):
        raise ValueError("Context must be a dictionary or JSON string")
    
    # 确保必需字段存在
    for field in ["messages", "tools", "resources"]:
        context.setdefault(field, [])
    context.setdefault("metadata", {})
    
    return context


def create_error_response(
    error_message: str,
    error_code: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    创建错误响应
    
    Args:
        error_message: 错误消息
        error_code: 错误代码
        details: 错误详情
        
    Returns:
        错误响应字典
        
    Example:
        >>> error = create_error_response("Tool not found", "TOOL_NOT_FOUND")
    """
    response = {
        "error": {
            "message": error_message,
            "code": error_code or "UNKNOWN_ERROR"
        }
    }
    
    if details:
        response["error"]["details"] = details
    
    return response


def create_success_response(
    data: Any,
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    创建成功响应
    
    Args:
        data: 响应数据
        metadata: 元数据
        
    Returns:
        成功响应字典
        
    Example:
        >>> response = create_success_response({"result": 42})
    """
    response = {
        "success": True,
        "data": data
    }
    
    if metadata:
        response["metadata"] = metadata
    
    return response


def validate_tool_arguments(schema: Dict[str, Any], arguments: Dict[str, Any]) -> tuple[bool, Optional[str]]:
    """
    根据 JSON Schema 验证工具参数
    
    Args:
        schema: 工具的 inputSchema 字典
        arguments: 实际传入的参数
    
    Returns:
        (is_valid, error_message) 元组
        
    Example:
        >>> schema = {
        ...     "type": "object",
        ...     "properties": {
        ...         "name": {"type": "string"},
        ...         "count": {"type": "integer"}
        ...     },
        ...     "required": ["name"]
        ... }
        >>> validate_tool_arguments(schema, {"name": "test"})
        (True, None)
    """
    try:
        # 检查参数是否为字典
        if not isinstance(arguments, dict):
            return False, "Arguments must be a dictionary"
        
        # 获取必需字段
        required = schema.get('required', [])
        properties = schema.get('properties', {})
        
        # 检查必需字段
        for field in required:
            if field not in arguments:
                return False, f"Missing required field: {field}"
        
        # 检查字段类型
        for field, value in arguments.items():
            if field in properties:
                prop_def = properties[field]
                expected_type = prop_def.get('type')
                
                if expected_type:
                    # 处理联合类型
                    if isinstance(expected_type, list):
                        valid_types = expected_type
                    else:
                        valid_types = [expected_type]
                    
                    # 检查值的类型
                    actual_type = type(value).__name__
                    
                    # 转换Python类型名到JSON Schema类型名
                    if actual_type == 'str':
                        actual_type = 'string'
                    elif actual_type == 'int':
                        actual_type = 'integer'
                    elif actual_type == 'float':
                        actual_type = 'number'
                    elif actual_type == 'bool':
                        actual_type = 'boolean'
                    elif actual_type == 'list':
                        actual_type = 'array'
                    elif actual_type == 'dict':
                        actual_type = 'object'
                    
                    if actual_type not in valid_types:
                        return False, f"Field '{field}' has invalid type: {actual_type}, expected one of: {valid_types}"
            
            # 如果字段不在schema中，且schema设置了additionalProperties为false，则报错
            elif 'additionalProperties' in schema and schema['additionalProperties'] is False:
                return False, f"Unexpected field: {field}"
        
        return True, None
    except Exception as e:
        return False, str(e)


__all__ = [
    "create_context",
    "parse_context",
    "create_error_response",
    "create_success_response",
    "validate_tool_arguments",
]
