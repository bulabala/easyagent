"""
测试简历解析工具
"""
import pytest
import sys
import os
import tempfile
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.parse_resume import parse_resume_tool, ParseResumeTool
from easy_agents.tools.response import ToolStatus


class TestParseResumeTool:
    """测试简历解析工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = parse_resume_tool
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "parse_resume"
        assert self.tool.description != ""
        assert len(self.tool.SUPPORTED_EXTENSIONS) > 0
    
    def test_get_parameters(self):
        """测试参数定义"""
        params = self.tool.get_parameters()
        assert len(params) > 0
        
        # 检查必需参数
        param_names = [p.name for p in params]
        assert "file_path" in param_names
    
    def test_empty_file_path(self):
        """测试空文件路径"""
        result = self.tool.run({"file_path": ""})
        assert result.status == ToolStatus.ERROR
        assert "不能为空" in result.text
    
    def test_nonexistent_file(self):
        """测试不存在的文件"""
        result = self.tool.run({"file_path": "/nonexistent/file.pdf"})
        assert result.status == ToolStatus.ERROR
        assert "文件不存在" in result.text
    
    def test_unsupported_format(self):
        """测试不支持的文件格式"""
        # 创建一个临时 txt 文件
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            temp_path = f.name
            f.write(b"test content")
        
        try:
            result = self.tool.run({"file_path": temp_path})
            assert result.status == ToolStatus.ERROR
            assert "不支持" in result.text or "Unsupported" in result.text
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_validate_format(self):
        """测试格式验证功能"""
        # 测试支持的格式
        supported_files = [
            "resume.pdf",
            "resume.doc",
            "resume.docx"
        ]
        
        for filename in supported_files:
            # 模拟文件路径（不需要真实存在）
            is_valid = self.tool.validate_format(filename)
            # 由于文件不存在，应该返回 False
            assert is_valid == False
        
        # 测试不支持的格式
        unsupported_files = ["resume.txt", "resume.jpg"]
        for filename in unsupported_files:
            is_valid = self.tool.validate_format(filename)
            assert is_valid == False
    
    def test_extract_structured_info_placeholder(self):
        """测试结构化信息提取（需要实际 PDF 文件）"""
        # 这个测试需要实际的 PDF 文件
        # 如果有测试文件，可以取消注释以下代码
        """
        test_pdf = "path/to/test_resume.pdf"
        if os.path.exists(test_pdf):
            result = self.tool.run({"file_path": test_pdf})
            assert result.status == ToolStatus.SUCCESS
            assert "name" in result.data
            assert "email" in result.data
            assert "skills" in result.data
        """
        pytest.skip("需要实际 PDF 文件进行测试")
    
    def test_batch_parse_empty(self):
        """测试批量解析空列表"""
        results = self.tool.batch_parse([])
        assert results == []
    
    def test_batch_parse_mixed(self):
        """测试批量解析混合结果"""
        # 混合存在和不存在的文件
        file_paths = [
            "/nonexistent1.pdf",
            "/nonexistent2.pdf"
        ]
        
        results = self.tool.batch_parse(file_paths)
        assert len(results) == 2
        
        # 所有结果都应该包含错误信息
        for result in results:
            assert "error" in result


class TestParseResumeToolExtraction:
    """测试简历解析提取逻辑"""
    
    def test_email_extraction(self):
        """测试邮箱提取"""
        tool = ParseResumeTool()
        
        test_text = """
        张三
        邮箱：zhangsan@example.com
        电话：13800138000
        """
        
        info = tool._extract_structured_info(test_text)
        assert info["email"] == "zhangsan@example.com"
    
    def test_phone_extraction(self):
        """测试电话提取"""
        tool = ParseResumeTool()
        
        test_text = """
        张三
        手机：13800138000
        """
        
        info = tool._extract_structured_info(test_text)
        assert info["phone"] == "13800138000"
    
    def test_work_years_extraction(self):
        """测试工作年限提取"""
        tool = ParseResumeTool()
        
        test_texts = [
            "拥有 5 年工作经验",
            "从业 10 年",
            "3year experience"
        ]
        
        expected_years = [5, 10, 3]
        
        for text, expected in zip(test_texts, expected_years):
            info = tool._extract_structured_info(text)
            assert info["work_years"] == expected
    
    def test_education_extraction(self):
        """测试学历提取"""
        tool = ParseResumeTool()
        
        test_texts = [
            "博士学历，计算机专业",
            "硕士研究生毕业",
            "本科学历",
            "专科毕业"
        ]
        
        expected_edu = ["博士", "硕士", "本科", "专科"]
        
        for text, expected in zip(test_texts, expected_edu):
            info = tool._extract_structured_info(text)
            assert info["education"] == expected
    
    def test_skills_extraction(self):
        """测试技能提取"""
        tool = ParseResumeTool()
        
        test_text = """
        熟悉 Python、Java、C++编程语言
        掌握 TensorFlow、PyTorch 深度学习框架
        了解机器学习、深度学习、自然语言处理技术
        """
        
        info = tool._extract_structured_info(test_text)
        assert len(info["skills"]) > 0
        assert "Python" in info["skills"]
        assert "TensorFlow" in info["skills"]
        assert "机器学习" in info["skills"]
    
    def test_section_splitting(self):
        """测试章节分割"""
        tool = ParseResumeTool()
        
        test_text = """
        工作经历
        2020-2024 阿里巴巴 高级算法工程师
        负责推荐系统研发
        
        项目经验
        双 11 推荐系统优化
        主导完成性能提升 30%
        
        获奖情况
        获得公司优秀员工奖
        """
        
        sections = tool._split_sections(test_text)
        assert "work_experience" in sections
        assert "project_experience" in sections
        assert "competitions" in sections
        assert len(sections["work_experience"]) > 0
        assert len(sections["project_experience"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
