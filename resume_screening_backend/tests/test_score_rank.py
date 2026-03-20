"""
测试四维评分排序工具 - 基于 easy_agents 框架重构
"""
import pytest
import sys
import os
import json
import numpy as np
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.score_rank import ScoreRankTool, score_rank_tool
from tools.semantic_match import SemanticMatchTool
from easy_agents.tools.response import ToolStatus, ToolResponse


class TestScoreRankTool:
    """测试四维评分排序工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = ScoreRankTool()
        
        # 准备测试数据
        self.sample_candidates = [
            {
                "resume_id": "res_001",
                "name": "张三",
                "education": "硕士",
                "work_years": 5,
                "skills": ["Python", "TensorFlow", "LLM"],
                "match_score": 0.85
            },
            {
                "resume_id": "res_002",
                "name": "李四",
                "education": "本科",
                "work_years": 3,
                "skills": ["Java", "Spring"],
                "match_score": 0.72
            },
            {
                "resume_id": "res_003",
                "name": "王五",
                "education": "博士",
                "work_years": 8,
                "skills": ["PyTorch", "深度学习", "顶会论文"],
                "project_experience": "多个 AI 项目",
                "match_score": 0.90
            }
        ]
        
        self.sample_fused_preference = {
            "description": "偏好有 AI 和 LLM 经验的候选人",
            "prefer_education": "硕士及以上",
            "prefer_work_years": 5,
            "priority_items": ["顶会论文", "LLM 经验"]
        }
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "score_rank"
        assert "四维评分" in self.tool.description
        assert self.tool.default_weights is not None
    
    def test_get_parameters(self):
        """测试参数定义完整性"""
        params = self.tool.get_parameters()
        assert isinstance(params, list)
        assert len(params) > 0
        
        # 验证包含所有必需的参数
        param_names = [p.name for p in params]
        assert "candidates" in param_names
        assert "fused_preference" in param_names
        assert "weights" in param_names
    
    def test_empty_candidates(self):
        """测试空候选人列表"""
        result = self.tool.run({
            "candidates": [],
            "fused_preference": self.sample_fused_preference
        })
        assert isinstance(result, ToolResponse)
        # 空列表应该返回错误响应
        assert result.status == ToolStatus.ERROR
        assert result.error_info is not None
        assert "候选简历列表不能为空" in result.text
        assert result.error_info["code"] == "INVALID_PARAM"

    def test_score_and_rank(self):
        """测试评分和排序（使用 ChromaDB 数据）"""
        
        # 在 ChromaDB 中插入测试数据，确保 match_score 的真实性
        semantic_tool = None
        try:
            semantic_tool = SemanticMatchTool()
            
            # 准备 ChromaDB 测试数据
            candidate_ids = ["res_001", "res_002", "res_003"]
            test_embeddings = [
                np.random.rand(384).tolist(),
                np.random.rand(384).tolist(),
                np.random.rand(384).tolist(),
            ]
            
            test_metadatas = [
                {
                    "resume_id": "res_001",
                    "name": "张三",
                    "work_years": 5,
                    "education": "硕士",
                    "major": "计算机科学与技术",
                    "skills": json.dumps(["Python", "TensorFlow", "LLM"]),
                    "description": "有 LLM 项目开发经验"
                },
                {
                    "resume_id": "res_002",
                    "name": "李四",
                    "work_years": 3,
                    "education": "本科",
                    "major": "软件工程",
                    "skills": json.dumps(["Java", "Spring"]),
                    "description": "传统后端开发"
                },
                {
                    "resume_id": "res_003",
                    "name": "王五",
                    "work_years": 8,
                    "education": "博士",
                    "major": "人工智能",
                    "skills": json.dumps(["PyTorch", "深度学习", "顶会论文"]),
                    "description": "研究方向为自然语言处理，发表过顶会论文"
                }
            ]
            
            # 添加到 ChromaDB
            semantic_tool.collection.add(
                ids=candidate_ids,
                embeddings=test_embeddings,
                metadatas=test_metadatas
            )
            
            # 执行语义匹配获取真实的 match_score
            criteria = "有 AI 和 LLM 经验的候选人"
            match_results = semantic_tool.execute(criteria, candidate_ids, top_k=3)
            
            # 更新候选人的 match_score
            for match_result in match_results:
                resume_id = match_result["resume_id"]
                match_score = match_result["match_score"]
                for candidate in self.sample_candidates:
                    if candidate["resume_id"] == resume_id:
                        candidate["match_score"] = match_score
                        break
            
            print(f"\n✓ 已从 ChromaDB 获取真实匹配分数")
            
        except Exception as e:
            print(f"⚠ ChromaDB 操作失败，使用预设分数：{e}")
        
        finally:
            # 清理 ChromaDB 数据
            if semantic_tool:
                try:
                    semantic_tool.collection.delete(ids=["res_001", "res_002", "res_003"])
                    print("✓ ChromaDB 测试数据已清理")
                except Exception:
                    pass
        
        # 执行评分和排序
        result = self.tool.run({
            "candidates": self.sample_candidates,
            "fused_preference": self.sample_fused_preference
        })
        
        # 验证返回结构
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert isinstance(result.data["scored_candidates"], list)
        assert len(result.data["scored_candidates"]) == len(self.sample_candidates)
        
        # 验证每个候选人的字段
        for candidate in result.data["scored_candidates"]:
            assert "resume_id" in candidate
            assert "scores" in candidate
            assert "total_score" in candidate
            assert "rank" in candidate
            assert "score_breakdown" in candidate
            
            # 验证分数范围
            assert 0 <= candidate["total_score"] <= 100
            for dim_score in candidate["scores"].values():
                assert 0 <= dim_score <= 100
        
        # 验证排序（降序）
        scored_list = result.data["scored_candidates"]
        for i in range(len(scored_list) - 1):
            assert scored_list[i]["total_score"] >= scored_list[i+1]["total_score"]
            assert scored_list[i]["rank"] == i + 1
        
        # 验证统计信息
        assert "statistics" in result.data
        stats = result.data["statistics"]
        assert stats["total_count"] == 3
        assert "avg_score" in stats
        assert "min_score" in stats
        assert "max_score" in stats
    
    def test_custom_weights(self):
        """测试自定义权重"""
        custom_weights = {
            "semantic_match": 0.4,
            "memory_match": 0.3,
            "resume_quality": 0.1,
            "user_priority": 0.2
        }
        
        result = self.tool.run({
            "candidates": self.sample_candidates,
            "fused_preference": self.sample_fused_preference,
            "weights": custom_weights
        })
        
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert len(result.data["scored_candidates"]) > 0
        
        # 验证使用了自定义权重
        first_candidate = result.data["scored_candidates"][0]
        assert "score_breakdown" in first_candidate
        assert "weights" in result.context
    
    def test_invalid_weights(self):
        """测试无效权重（和不为 1）"""
        invalid_weights = {
            "semantic_match": 0.5,
            "memory_match": 0.5,
            "resume_quality": 0.5,
            "user_priority": 0.5
        }
        
        result = self.tool.run({
            "candidates": self.sample_candidates,
            "fused_preference": self.sample_fused_preference,
            "weights": invalid_weights
        })
        
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.ERROR
        assert "权重和必须为 1" in result.error_info["message"]
    
    def test_four_dimension_calculation(self):
        """测试四维得分计算"""
        candidate = self.sample_candidates[0]
        scores = self.tool._calculate_four_dimensions(
            candidate,
            self.sample_fused_preference
        )
        
        assert "semantic_match" in scores
        assert "memory_match" in scores
        assert "resume_quality" in scores
        assert "user_priority" in scores
        
        # 验证分数范围
        for score in scores.values():
            assert 0 <= score <= 100
    
    def test_score_statistics(self):
        """测试评分统计"""
        # 先执行评分
        result = self.tool.run({
            "candidates": self.sample_candidates,
            "fused_preference": self.sample_fused_preference
        })
        
        scored_candidates = result.data["scored_candidates"]
        stats = self.tool._calculate_statistics(scored_candidates)
        
        assert "total_count" in stats
        assert "avg_score" in stats
        assert "min_score" in stats
        assert "max_score" in stats
        assert stats["total_count"] == 3
    
    def test_convenience_function(self):
        """测试便捷函数"""
        assert hasattr(score_rank_tool, 'run')
        
        result = score_rank_tool.run({
            "candidates": self.sample_candidates,
            "fused_preference": self.sample_fused_preference
        })
        assert isinstance(result, ToolResponse)
        assert result.status == ToolStatus.SUCCESS
        assert len(result.data["scored_candidates"]) > 0
        assert result.data["scored_candidates"][0]["rank"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
