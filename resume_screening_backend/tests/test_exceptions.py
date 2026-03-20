"""
测试异常模块
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.exceptions import (
    ResumeScreeningException,
    LLMException,
    ToolException,
    AgentException,
    ConfigException,
    DatabaseException,
    ValidationException,
    StorageException,
    NotFoundException,
    ConflictException
)


class TestExceptions:
    """测试异常类"""
    
    def test_base_exception(self):
        """测试根异常类"""
        exc = ResumeScreeningException("测试错误")
        assert str(exc) == "测试错误"
        assert exc.message == "测试错误"
        assert exc.details == {}
    
    def test_base_exception_with_details(self):
        """测试带详细信息的异常"""
        details = {"code": 400, "field": "email"}
        exc = ResumeScreeningException("验证失败", details)
        assert exc.message == "验证失败"
        assert exc.details == details
    
    def test_to_dict_method(self):
        """测试 to_dict 方法"""
        exc = ToolException("工具执行失败", {"tool_name": "parse_resume"})
        result = exc.to_dict()
        
        assert result["error"] == "ToolException"
        assert result["message"] == "工具执行失败"
        assert result["details"]["tool_name"] == "parse_resume"
    
    def test_llm_exception(self):
        """测试 LLM 异常"""
        exc = LLMException("LLM API 调用超时")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_tool_exception(self):
        """测试工具异常"""
        exc = ToolException("PDF 解析失败")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_agent_exception(self):
        """测试智能体异常"""
        exc = AgentException("ReAct 推理中断")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_config_exception(self):
        """测试配置异常"""
        exc = ConfigException("缺少必要配置项")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_database_exception(self):
        """测试数据库异常"""
        exc = DatabaseException("SQL 执行失败")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_validation_exception(self):
        """测试验证异常"""
        exc = ValidationException("数据格式错误", {"field": "email", "value": "invalid"})
        assert isinstance(exc, ResumeScreeningException)
    
    def test_storage_exception(self):
        """测试存储异常"""
        exc = StorageException("文件上传失败")
        assert isinstance(exc, ResumeScreeningException)
    
    def test_not_found_exception(self):
        """测试未找到异常"""
        exc = NotFoundException("简历不存在", {"resume_id": "res_001"})
        assert isinstance(exc, ResumeScreeningException)
    
    def test_conflict_exception(self):
        """测试冲突异常"""
        exc = ConflictException("简历已存在")
        assert isinstance(exc, ResumeScreeningException)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
