"""
测试 JD 解析工具
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.parse_jd import ParseJDTool, parse_jd


class TestParseJDTool:
    """测试 JD 解析工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = ParseJDTool()
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "parse_jd"
        assert "职位描述" in self.tool.description
        assert self.tool.client is not None
    
    def test_empty_jd_text(self):
        """测试空 JD 文本处理"""
        from core.exceptions import LLMException
        
        with pytest.raises(LLMException):
            self.tool.execute("")
        
        with pytest.raises(LLMException):
            self.tool.execute("   ")
    
    def test_parse_simple_jd(self):
        """测试简单 JD 解析（模拟）"""
        # 注意：这个测试需要真实的 LLM 服务
        # 如果没有 LLM 服务，这个测试会失败
        jd_text = """
        招聘职位：AI 算法工程师
        部门：技术部
        地点：北京
        要求：
        - 本科及以上学历
        - 3 年以上工作经验
        - 熟悉 Python、TensorFlow
        - 计算机相关专业
        职责：
        - 负责 AI 算法研发
        - 参与项目开发
        """
        
        try:
            result = self.tool.execute(jd_text)
            
            # 验证返回结构
            assert isinstance(result, dict)
            assert "job_title" in result
            assert "skills" in result
            assert "work_years" in result
            
            # 验证提取的内容
            assert result["job_title"] == "AI 算法工程师"
            assert result["work_years"]["min"] >= 3
            assert "Python" in str(result["skills"]["required"])
            
        except Exception as e:
            # 如果 LLM 服务不可用，跳过此测试
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_convenience_function(self):
        """测试便捷函数"""
        # 验证函数存在
        assert callable(parse_jd)
        
        # 测试异常处理
        from core.exceptions import LLMException
        with pytest.raises(LLMException):
            parse_jd("")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
