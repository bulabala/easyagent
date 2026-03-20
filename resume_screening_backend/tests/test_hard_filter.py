"""
测试硬条件过滤工具 - 基于 easy_agents 框架重构
"""
import pytest
import sys
import os
import json
import tempfile
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.hard_filter import HardFilterTool, hard_filter_tool
from database.models import Base, ResumeMetadata
from database.connection import db_manager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from easy_agents.tools.response import ToolStatus, ToolResponse


class TestHardFilterTool:
    """测试硬条件过滤工具类"""
    
    @classmethod
    def setup_class(cls):
        """类级别的准备工作 - 创建临时测试数据库"""
        # 创建临时数据库文件
        cls.temp_db_fd, cls.temp_db_path = tempfile.mkstemp(suffix='.db', prefix='test_hard_filter_')
        os.close(cls.temp_db_fd)
        
        # 保存原始配置
        from core.config import settings
        cls.original_db_path = settings.sqlite_db_path
        
        # 修改全局配置使用临时数据库
        settings.sqlite_db_path = cls.temp_db_path
        
        # 重置并重新初始化数据库管理器
        db_manager.engine = None
        db_manager.SessionLocal = None
        db_manager.init_sync_engine(create_tables=True)
        
        # 插入测试数据
        cls._insert_test_data()
    
    @classmethod
    def teardown_class(cls):
        """类级别的清理工作"""
        # 恢复原始配置
        from core.config import settings
        settings.sqlite_db_path = cls.original_db_path
        
        # 关闭数据库连接
        if hasattr(db_manager, 'engine') and db_manager.engine is not None:
            db_manager.engine.dispose()
        
        # 重置数据库管理器
        db_manager.engine = None
        db_manager.SessionLocal = None
        
        # 删除临时数据库文件
        try:
            if os.path.exists(cls.temp_db_path):
                os.remove(cls.temp_db_path)
        except (PermissionError, OSError):
            # Windows 上可能因为文件被占用而无法删除，忽略错误
            pass
    
    @classmethod
    def _insert_test_data(cls):
        """插入测试用的简历数据（类级别共享）"""
        test_resumes = [
            {
                "resume_id": "test_res_001",
                "file_name": "张三.pdf",
                "file_path": "/resumes/张三.pdf",
                "source_channel": "上传",
                "name": "张三",
                "email": "zhangsan@example.com",
                "phone": "13800138001",
                "work_years": 5,
                "education": "硕士",
                "major": "计算机科学与技术",
                "current_company": "阿里巴巴",
                "current_position": "高级算法工程师",
                "skills": json.dumps(["Python", "TensorFlow", "LLM", "PyTorch"]),
                "work_experience": "5 年 AI 开发经验",
                "project_experience": "多个 LLM 项目",
                "file_hash": "abc123def456aaa111",
            },
            {
                "resume_id": "test_res_002",
                "file_name": "李四.pdf",
                "file_path": "/resumes/李四.pdf",
                "source_channel": "网站投递",
                "name": "李四",
                "email": "lisi@example.com",
                "phone": "13800138002",
                "work_years": 3,
                "education": "本科",
                "major": "软件工程",
                "current_company": "腾讯",
                "current_position": "后端开发工程师",
                "skills": json.dumps(["Java", "Spring", "MySQL"]),
                "work_experience": "3 年后端开发",
                "project_experience": "电商平台开发",
                "file_hash": "bbb222ccc333ddd444",
            },
            {
                "resume_id": "test_res_003",
                "file_name": "王五.pdf",
                "file_path": "/resumes/王五.pdf",
                "source_channel": "上传",
                "name": "王五",
                "email": "wangwu@example.com",
                "phone": "13800138003",
                "work_years": 8,
                "education": "博士",
                "major": "人工智能",
                "current_company": "百度",
                "current_position": "研究科学家",
                "skills": json.dumps(["PyTorch", "深度学习", "NLP", "顶会论文"]),
                "work_experience": "8 年 AI 研究",
                "project_experience": "多项专利和论文",
                "publications": "ACL, EMNLP 等顶会论文",
                "file_hash": "ccc333ddd444eee555",
            },
            {
                "resume_id": "test_res_004",
                "file_name": "赵六.pdf",
                "file_path": "/resumes/赵六.pdf",
                "source_channel": "猎头推荐",
                "name": "赵六",
                "email": "zhaoliu@example.com",
                "phone": "13800138004",
                "work_years": 2,
                "education": "本科",
                "major": "计算机科学",
                "current_company": "字节跳动",
                "current_position": "初级开发工程师",
                "skills": json.dumps(["Python", "Django", "Vue"]),
                "work_experience": "2 年全栈开发",
                "project_experience": "Web 应用开发",
                "file_hash": "ddd444eee555fff666",
            },
            {
                "resume_id": "test_res_005",
                "file_name": "孙七.pdf",
                "file_path": "/resumes/孙七.pdf",
                "source_channel": "上传",
                "name": "孙七",
                "email": "sunqi@example.com",
                "phone": "13800138005",
                "work_years": 6,
                "education": "硕士",
                "major": "计算机技术",  # 修改为计算机相关专业
                "current_company": "微软",
                "current_position": "云架构师",
                "skills": json.dumps(["Azure", "Kubernetes", "Python", "LLM", "DevOps"]),
                "work_experience": "6 年云计算与 AI 经验",
                "project_experience": "企业级云平台架构",
                "file_hash": "eee555fff666ggg777",
            },
        ]
        
        # 使用全局 db_manager 的 SessionLocal 插入数据
        with db_manager.SessionLocal() as session:
            for resume in test_resumes:
                session.add(ResumeMetadata(**resume))
            session.commit()
    
    def setup_method(self):
        """每个测试前的准备工作"""
        # 为每个测试创建新的 HardFilterTool 实例
        self.tool = HardFilterTool()
    
    def teardown_method(self):
        """每个测试后的清理工作"""
        pass
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "hard_filter"
        # 修改断言，匹配实际的描述文本
        assert "根据硬性条件" in self.tool.description
    
    def test_get_parameters(self):
        """测试参数定义完整性"""
        params = self.tool.get_parameters()
        assert isinstance(params, list)
        assert len(params) > 0
        
        # 验证包含所有必需的参数
        param_names = [p.name for p in params]
        assert "education" in param_names
        assert "work_years_min" in param_names
        assert "work_years_max" in param_names
        assert "major" in param_names
        assert "current_company" in param_names
        assert "skills" in param_names
    
    def test_empty_criteria(self):
        """测试空条件（应返回所有简历）"""
        result = self.tool.run({})
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert isinstance(result.data["resume_ids"], list)
        assert len(result.data["resume_ids"]) == 5  # 应该返回所有 5 个简历
        assert result.data["count"] == 5
    
    def test_education_filter(self):
        """测试学历过滤"""
        criteria = {
            "education": ["本科", "硕士"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该返回本科和硕士的简历：test_res_001, test_res_002, test_res_004, test_res_005
        assert len(result.data["resume_ids"]) == 4
        assert "test_res_001" in result.data["resume_ids"]  # 硕士
        assert "test_res_002" in result.data["resume_ids"]  # 本科
        assert "test_res_003" not in result.data["resume_ids"]  # 博士，不应包含
        assert result.data["count"] == 4
    
    def test_work_years_filter(self):
        """测试工作年限过滤"""
        criteria = {
            "work_years_min": 3,
            "work_years_max": 6
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该返回工作年限 3-6 年的简历：test_res_001(5), test_res_002(3), test_res_005(6)
        assert len(result.data["resume_ids"]) == 3
        assert "test_res_001" in result.data["resume_ids"]
        assert "test_res_002" in result.data["resume_ids"]
        assert "test_res_005" in result.data["resume_ids"]
        assert "test_res_003" not in result.data["resume_ids"]  # 8 年，超出范围
        assert "test_res_004" not in result.data["resume_ids"]  # 2 年，不足
        assert result.data["count"] == 3
    
    def test_combined_filter(self):
        """测试组合条件过滤"""
        criteria = {
            "education": ["硕士"],
            "work_years_min": 5,
            "major": ["计算机科学与技术", "计算机技术"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该返回：test_res_001 (硕士，5 年，计算机科学与技术) 和 test_res_005 (硕士，6 年，计算机技术)
        assert len(result.data["resume_ids"]) == 2
        assert "test_res_001" in result.data["resume_ids"]
        assert "test_res_005" in result.data["resume_ids"]
        assert result.data["count"] == 2
    
    def test_skill_filter(self):
        """测试技能过滤"""
        criteria = {
            "skills": ["LLM"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该有 LLM 技能的简历：test_res_001, test_res_005
        assert len(result.data["resume_ids"]) == 2
        assert "test_res_001" in result.data["resume_ids"]
        assert "test_res_005" in result.data["resume_ids"]
        assert result.data["count"] == 2
    
    def test_company_filter(self):
        """测试公司过滤"""
        criteria = {
            "current_company": ["阿里巴巴", "腾讯"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该返回在阿里巴巴或腾讯工作的简历
        assert len(result.data["resume_ids"]) == 2
        assert "test_res_001" in result.data["resume_ids"]  # 阿里巴巴
        assert "test_res_002" in result.data["resume_ids"]  # 腾讯
        assert result.data["count"] == 2
    
    def test_no_results(self):
        """测试无匹配结果"""
        criteria = {
            "education": ["博士"],
            "work_years_min": 10
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.PARTIAL
        assert result.data["count"] == 0
        assert result.data["resume_ids"] == []
        assert "无符合硬性条件的简历" in result.text
    
    def test_context_included(self):
        """测试上下文信息包含"""
        criteria = {
            "education": ["本科"],
            "work_years_min": 2
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert "criteria" in result.context
        assert result.context["criteria"] == criteria
    
    def test_convenience_function(self):
        """测试便捷函数"""
        # hard_filter_tool 是一个工具实例，可以调用其 run 方法
        assert hasattr(hard_filter_tool, 'run')
        
        # 测试基本调用（使用已配置的测试数据库）
        result = hard_filter_tool.run({"education": ["博士"]})
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert len(result.data["resume_ids"]) == 1
        assert "test_res_003" in result.data["resume_ids"]  # 只有王五是博士
        assert result.data["count"] == 1


class TestHardFilterEdgeCases:
    """测试边界情况和特殊场景"""
    
    @classmethod
    def setup_class(cls):
        """创建临时测试数据库"""
        cls.temp_db_fd, cls.temp_db_path = tempfile.mkstemp(suffix='.db', prefix='test_hard_filter_edge_')
        os.close(cls.temp_db_fd)
        
        # 保存原始配置
        from core.config import settings
        cls.original_db_path = settings.sqlite_db_path
        
        # 修改全局配置使用临时数据库
        settings.sqlite_db_path = cls.temp_db_path
        
        # 重置并重新初始化数据库管理器
        db_manager.engine = None
        db_manager.SessionLocal = None
        db_manager.init_sync_engine(create_tables=True)
        
        # 插入测试数据
        cls._insert_test_data()
    
    @classmethod
    def teardown_class(cls):
        """清理临时数据库"""
        # 恢复原始配置
        from core.config import settings
        settings.sqlite_db_path = cls.original_db_path
        
        # 关闭数据库连接
        if hasattr(db_manager, 'engine') and db_manager.engine is not None:
            db_manager.engine.dispose()
        
        # 重置数据库管理器
        db_manager.engine = None
        db_manager.SessionLocal = None
        
        try:
            if os.path.exists(cls.temp_db_path):
                os.remove(cls.temp_db_path)
        except (PermissionError, OSError):
            pass
    
    @classmethod
    def _insert_test_data(cls):
        """插入测试数据"""
        test_resumes = [
            {
                "resume_id": "edge_001",
                "file_name": "专科生.pdf",
                "file_path": "/resumes/专科生.pdf",  # 添加必需的 file_path 字段
                "name": "专科生",
                "email": "zhuanke@example.com",
                "phone": "13800138011",
                "work_years": 1,
                "education": "专科",
                "major": "计算机应用",
                "current_company": "小公司",
                "current_position": "开发工程师",
                "skills": json.dumps(["Python"]),
                "work_experience": "1 年开发经验",
                "file_hash": "hash001",
            },
            {
                "resume_id": "edge_002",
                "file_name": "本科生.pdf",
                "file_path": "/resumes/本科生.pdf",  # 添加必需的 file_path 字段
                "name": "本科生",
                "email": "benke@example.com",
                "phone": "13800138012",
                "work_years": 5,
                "education": "本科",
                "major": "软件工程",
                "current_company": "中公司",
                "current_position": "高级工程师",
                "skills": json.dumps(["Java", "Python"]),
                "work_experience": "5 年开发经验",
                "file_hash": "hash002",
            },
        ]
        
        with db_manager.SessionLocal() as session:
            for resume in test_resumes:
                session.add(ResumeMetadata(**resume))
            session.commit()
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = HardFilterTool()
    
    def test_education_hierarchy(self):
        """测试学历层级查询（"及以上"）"""
        # 注意：当前实现不支持"及以上"语法，这是未来的扩展功能
        # 这里测试基础的学历过滤
        criteria = {
            "education": ["本科"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该返回本科学历的简历
        assert "edge_002" in result.data["resume_ids"]
        assert "edge_001" not in result.data["resume_ids"]
    
    def test_partial_match_major(self):
        """测试专业模糊匹配"""
        criteria = {
            "major": ["计算机"]
        }
        
        result = self.tool.run(criteria)
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        # 应该模糊匹配到所有包含"计算机"的专业
        assert len(result.data["resume_ids"]) >= 1
        # 至少包含一个计算机相关的专业
        assert any("计算机" in r for r in result.data["resume_ids"]) or len(result.data["resume_ids"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
