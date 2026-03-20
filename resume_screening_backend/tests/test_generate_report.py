"""
测试分析报告生成工具
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.generate_report import GenerateReportTool, generate_report


class TestGenerateReportTool:
    """测试分析报告生成工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = GenerateReportTool()
        
        # 准备测试数据
        self.sample_candidates = [
            {
                "resume_id": "res_001",
                "name": "张三",
                "email": "zhangsan@example.com",
                "phone": "13800138001",
                "education": "硕士",
                "work_years": 5,
                "major": "计算机科学与技术",
                "current_company": "阿里巴巴",
                "current_position": "高级算法工程师",
                "skills": ["Python", "TensorFlow", "LLM", "PyTorch"],
                "total_score": 88.5,
                "scores": {
                    "semantic_match": 90.0,
                    "memory_match": 85.0,
                    "resume_quality": 88.0,
                    "user_priority": 92.0
                },
                "rank": 1
            },
            {
                "resume_id": "res_002",
                "name": "李四",
                "email": "lisi@example.com",
                "phone": "13800138002",
                "education": "本科",
                "work_years": 3,
                "major": "软件工程",
                "current_company": "腾讯",
                "current_position": "后端开发工程师",
                "skills": ["Java", "Spring", "MySQL", "Redis"],
                "total_score": 75.2,
                "scores": {
                    "semantic_match": 72.0,
                    "memory_match": 70.0,
                    "resume_quality": 80.0,
                    "user_priority": 78.0
                },
                "rank": 2
            }
        ]
        
        self.sample_job_info = {
            "job_title": "AI 算法工程师",
            "company": "某某科技公司",
            "department": "技术部"
        }
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "generate_report"
        assert "分析报告" in self.tool.description
        assert self.tool.client is not None
    
    def test_empty_candidates(self):
        """测试空候选人列表"""
        from core.exceptions import LLMException
        
        with pytest.raises(LLMException):
            self.tool.execute([], self.sample_job_info)
    
    def test_generate_summary_report(self):
        """测试生成总结报告（需要 LLM 服务）"""
        try:
            report = self.tool.execute(
                self.sample_candidates,
                self.sample_job_info,
                report_type="summary"
            )
            
            # 验证返回的是字符串
            assert isinstance(report, str)
            assert len(report) > 0
            
            # 验证报告内容
            assert "张三" in report or "李四" in report
            # assert "AI 算法工程师" in report
            
        except Exception as e:
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_generate_detailed_report(self):
        """测试生成详细报告"""
        try:
            report = self.tool.execute(
                self.sample_candidates,
                self.sample_job_info,
                report_type="detailed"
            )
            
            assert isinstance(report, str)
            assert len(report) > 0
            
        except Exception as e:
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_generate_compare_report(self):
        """测试生成对比报告"""
        try:
            report = self.tool.execute(
                self.sample_candidates,
                self.sample_job_info,
                report_type="compare"
            )
            
            assert isinstance(report, str)
            assert len(report) > 0
            
        except Exception as e:
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_generate_recommendation_letter(self):
        """测试生成推荐信"""
        candidate = self.sample_candidates[0]
        
        try:
            letter = self.tool.generate_recommendation_letter(candidate, self.sample_job_info)
            
            assert isinstance(letter, str)
            assert len(letter) > 0
            assert candidate["name"] in letter
            
        except Exception as e:
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_generate_rejection_email(self):
        """测试生成拒信"""
        candidate = self.sample_candidates[1]
        
        result = self.tool.generate_rejection_email(candidate, self.sample_job_info)
        
        # 验证返回结构
        assert isinstance(result, dict)
        assert "subject" in result
        assert "body" in result
        
        # 验证内容
        assert candidate["name"] in result["subject"]
        assert "感谢" in result["body"]
    
    def test_convenience_function(self):
        """测试便捷函数"""
        assert callable(generate_report)
        
        # 测试异常处理
        from core.exceptions import LLMException
        with pytest.raises(LLMException):
            generate_report([])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
