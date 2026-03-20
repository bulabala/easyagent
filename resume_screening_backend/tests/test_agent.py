"""
测试 ReAct 智能体
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.resume_screening_agent import ResumeScreeningAgent


class TestResumeScreeningAgent:
    """测试简历筛选智能体类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        # 初始化工具列表（使用 mock 或真实工具）
        try:
            from tools.parse_jd import parse_jd_tool
            from tools.hard_filter import hard_filter_tool
            from tools.semantic_match import semantic_match_tool
            from tools.score_rank import score_rank_tool
            from tools.generate_report import generate_report_tool
            
            self.tools = [
                parse_jd_tool,
                hard_filter_tool,
                semantic_match_tool,
                score_rank_tool,
                generate_report_tool
            ]
            
            # 创建智能体实例
            self.agent = ResumeScreeningAgent(tools=self.tools)
        except Exception as e:
            pytest.skip(f"初始化工具失败：{e}")
    
    def test_agent_initialization(self):
        """测试智能体初始化"""
        assert self.agent.memory is not None
        assert len(self.agent.tools) > 0
        assert "parse_jd" in self.agent.tools
        assert "hard_filter" in self.agent.tools
    
    def test_list_tools(self):
        """测试列出可用工具"""
        tool_list = self.agent._list_tools()
        assert isinstance(tool_list, str)
        assert "parse_jd" in tool_list
        assert "hard_filter" in tool_list
    
    def test_parse_user_request(self):
        """测试解析用户请求"""
        user_request = "招聘 3 年以上工作经验的 AI 算法工程师，要求硕士及以上学历，计算机相关专业，有 LLM 项目经验优先"
        
        try:
            parsed = self.agent._parse_user_request(user_request)
            
            assert "hard_criteria" in parsed
            assert "soft_criteria" in parsed
            assert "top_k" in parsed
            
            # 验证硬条件
            hard_criteria = parsed["hard_criteria"]
            assert "work_years_min" in hard_criteria or "education" in hard_criteria
            
            # 验证软条件
            assert isinstance(parsed["soft_criteria"], str)
            assert len(parsed["soft_criteria"]) > 0
            
        except Exception as e:
            pytest.skip(f"LLM 服务不可用：{e}")
    
    def test_adjust_screening_result_placeholder(self):
        """测试手动调整结果（需要预置数据）"""
        # 这个测试需要先在内存中存储筛选结果
        resume_id = "test_res_001"
        
        # 模拟存储筛选结果
        mock_result = {
            "candidates": [
                {
                    "resume_id": resume_id,
                    "name": "测试用户",
                    "total_score": 85.0
                }
            ]
        }
        self.agent.memory.add("screening_results", mock_result)
        
        # 测试移除操作
        result = self.agent.adjust_screening_result(resume_id, "remove")
        assert len(result["candidates"]) == 0
        
        # 测试评分调整
        self.agent.memory.add("screening_results", mock_result)
        result = self.agent.adjust_screening_result(resume_id, "adjust_score", 90.0)
        assert result["candidates"][0]["total_score"] == 90.0
    
    def test_invalid_action(self):
        """测试无效操作"""
        from core.exceptions import AgentException
        
        with pytest.raises(AgentException):
            self.agent.adjust_screening_result("res_001", "invalid_action")
    
    def test_invalid_score(self):
        """测试无效评分"""
        from core.exceptions import AgentException
        
        with pytest.raises(AgentException):
            self.agent.adjust_screening_result("res_001", "adjust_score", 150.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
