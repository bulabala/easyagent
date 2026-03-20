"""
四维评分排序工具 - 基于 easy_agents Tool 基类重构
基于 HR 偏好融合、简历质量等多维度进行综合评分和排序
"""
from typing import Dict, List, Optional, Any
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from core.config import settings


class ScoreRankTool(Tool):
    """
    四维评分排序工具
    
    四个维度：
    1. semantic_match: 软条件语义匹配得分
    2. memory_match: 语义记忆匹配得分（HR 偏好匹配度）
    3. resume_quality: 简历质量得分
    4. user_priority: 用户重点要求得分
    """
    
    def __init__(self):
        super().__init__(
            name="score_rank",
            description="基于四维评分体系对候选人进行综合评分和排序",
            expandable=False
        )
        
        self.default_weights = settings.dimension_weights
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="candidates",
                type="array",
                description="候选简历列表，每个包含基本信息和匹配分数",
                required=True
            ),
            ToolParameter(
                name="fused_preference",
                type="object",
                description="融合偏好（HR 个人偏好 + 市场需求）",
                required=True
            ),
            ToolParameter(
                name="weights",
                type="object",
                description="四维权重配置，默认使用 settings 中的配置",
                required=False,
                default=None
            )
        ]
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行四维评分和排序
        
        Args:
            parameters: 参数字典，包含 candidates、fused_preference、weights
            
        Returns:
            ToolResponse: 评分后的候选人列表
        """
        candidates = parameters.get("candidates", [])
        fused_preference = parameters.get("fused_preference", {})
        weights = parameters.get("weights", None)
        
        # 参数校验
        if not candidates or not isinstance(candidates, list):
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAM,
                message="候选简历列表不能为空"
            )
        
        if not fused_preference:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAM,
                message="融合偏好不能为空"
            )
        
        try:
            # 使用默认权重或自定义权重
            if weights is None:
                weights = self.default_weights
            
            # 验证权重和为 1
            total_weight = sum(weights.values())
            if abs(total_weight - 1.0) > 0.001:
                return ToolResponse.error(
                    code=ToolErrorCode.INVALID_PARAM,
                    message=f"权重和必须为 1，当前为{total_weight:.2f}"
                )
            
            scored_candidates = []
            
            for candidate in candidates:
                # 计算四维得分
                scores = self._calculate_four_dimensions(
                    candidate,
                    fused_preference
                )
                
                # 计算加权总分
                total_score = (
                    scores["semantic_match"] * weights.get("semantic_match", 0.35) +
                    scores["memory_match"] * weights.get("memory_match", 0.25) +
                    scores["resume_quality"] * weights.get("resume_quality", 0.15) +
                    scores["user_priority"] * weights.get("user_priority", 0.25)
                )
                
                # 构建结果对象
                scored_candidate = {
                    **candidate,
                    "scores": scores,
                    "total_score": round(total_score, 2),
                    "score_breakdown": {
                        "semantic_match": f"{scores['semantic_match']:.2f} × {weights.get('semantic_match', 0.35):.2f}",
                        "memory_match": f"{scores['memory_match']:.2f} × {weights.get('memory_match', 0.25):.2f}",
                        "resume_quality": f"{scores['resume_quality']:.2f} × {weights.get('resume_quality', 0.15):.2f}",
                        "user_priority": f"{scores['user_priority']:.2f} × {weights.get('user_priority', 0.25):.2f}"
                    }
                }
                
                scored_candidates.append(scored_candidate)
            
            # 按总分降序排序
            scored_candidates.sort(key=lambda x: x["total_score"], reverse=True)
            
            # 添加排名
            for i, candidate in enumerate(scored_candidates):
                candidate["rank"] = i + 1
            
            # 计算统计信息
            stats = self._calculate_statistics(scored_candidates)
            
            return ToolResponse.success(
                text=f"成功对 {len(scored_candidates)} 位候选人进行评分排序",
                data={
                    "scored_candidates": scored_candidates,
                    "count": len(scored_candidates),
                    "statistics": stats
                },
                context={
                    "weights": weights,
                    "fused_preference_summary": fused_preference.get("description", "")
                }
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"评分排序失败：{str(e)}"
            )
    
    def _calculate_four_dimensions(
        self,
        candidate: Dict[str, Any],
        fused_preference: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        计算四维得分
        
        Args:
            candidate: 候选人信息
            fused_preference: 融合偏好
            
        Returns:
            四维得分数典
        """
        scores = {
            "semantic_match": self._calc_semantic_match(candidate),
            "memory_match": self._calc_memory_match(candidate, fused_preference),
            "resume_quality": self._calc_resume_quality(candidate),
            "user_priority": self._calc_user_priority(candidate, fused_preference)
        }
        
        return scores
    
    def _calc_semantic_match(self, candidate: Dict[str, Any]) -> float:
        """计算软条件语义匹配得分"""
        if "match_score" in candidate:
            return candidate["match_score"] * 100
        
        skills = candidate.get("skills", [])
        if isinstance(skills, list) and len(skills) > 0:
            skill_score = min(len(skills) * 10, 100)
            return skill_score
        
        return 50.0
    
    def _calc_memory_match(
        self,
        candidate: Dict[str, Any],
        fused_preference: Dict[str, Any]
    ) -> float:
        """计算语义记忆匹配得分"""
        score = 50.0
        
        prefer_education = fused_preference.get("prefer_education")
        candidate_education = candidate.get("education")
        
        if prefer_education and candidate_education:
            edu_levels = {"专科": 1, "本科": 2, "硕士": 3, "博士": 4}
            cand_level = edu_levels.get(candidate_education, 2)
            pref_level = edu_levels.get(prefer_education, 2)
            
            if cand_level >= pref_level:
                score += 20
            elif cand_level == pref_level - 1:
                score += 10
        
        prefer_years = fused_preference.get("prefer_work_years", 0)
        candidate_years = candidate.get("work_years", 0)
        
        if candidate_years >= prefer_years:
            score += 15
        elif candidate_years >= prefer_years * 0.7:
            score += 8
        
        return min(score, 100)
    
    def _calc_resume_quality(self, candidate: Dict[str, Any]) -> float:
        """计算简历质量得分"""
        score = 50.0
        
        required_fields = ["name", "email", "phone", "work_years", "education"]
        filled_count = sum(1 for field in required_fields if candidate.get(field))
        score += (filled_count / len(required_fields)) * 30
        
        skills = candidate.get("skills", [])
        if isinstance(skills, list) and len(skills) > 0:
            score += min(len(skills) * 2, 20)
        
        if candidate.get("project_experience"):
            score += 10
        
        if candidate.get("publications"):
            score += 10
        
        return min(score, 100)
    
    def _calc_user_priority(
        self,
        candidate: Dict[str, Any],
        fused_preference: Dict[str, Any]
    ) -> float:
        """计算用户重点要求得分"""
        score = 50.0
        
        priority_items = fused_preference.get("priority_items", [])
        
        if not priority_items:
            return score
        
        for item in priority_items:
            if self._check_priority_item(candidate, item):
                score += 15
        
        return min(score, 100)
    
    def _check_priority_item(
        self,
        candidate: Dict[str, Any],
        priority_item: str
    ) -> bool:
        """检查是否满足某个优先条件"""
        priority_keywords = {
            "顶会论文": ["paper", "publication", "论文", "conference"],
            "算法竞赛": ["competition", "award", "竞赛", "获奖"],
            "大厂经历": ["阿里巴巴", "腾讯", "字节", "百度", "google", "microsoft"],
            "开源贡献": ["github", "open source", "开源"],
            "LLM 经验": ["llm", "大模型", "transformer", "gpt"]
        }
        
        for keyword, related_words in priority_keywords.items():
            if keyword in priority_item:
                candidate_str = str(candidate).lower()
                if any(word.lower() in candidate_str for word in related_words):
                    return True
        
        return False
    
    def _calculate_statistics(
        self,
        scored_candidates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """计算评分统计信息"""
        if not scored_candidates:
            return {}
        
        total_scores = [c["total_score"] for c in scored_candidates]
        
        stats = {
            "total_count": len(scored_candidates),
            "avg_score": round(float(np.mean(total_scores)), 2),
            "min_score": round(float(np.min(total_scores)), 2),
            "max_score": round(float(np.max(total_scores)), 2),
            "std_score": round(float(np.std(total_scores)), 2),
            "median_score": round(float(np.median(total_scores)), 2)
        }
        
        dimension_scores = {
            "semantic_match": [],
            "memory_match": [],
            "resume_quality": [],
            "user_priority": []
        }
        
        for candidate in scored_candidates:
            for dim in dimension_scores.keys():
                dimension_scores[dim].append(candidate["scores"][dim])
        
        for dim, scores in dimension_scores.items():
            stats[f"avg_{dim}"] = round(float(np.mean(scores)), 2)
        
        return stats


# 全局工具实例
score_rank_tool = ScoreRankTool()


if __name__ == "__main__":
    # 测试代码
    test_candidates = [
        {
            "resume_id": "res_001",
            "name": "张三",
            "work_years": 5,
            "education": "硕士",
            "skills": ["Python", "TensorFlow"]
        }
    ]
    
    test_preference = {
        "description": "偏好有 AI 项目经验的候选人",
        "prefer_education": "硕士",
        "prefer_work_years": 3
    }
    
    result = score_rank_tool.run({
        "candidates": test_candidates,
        "fused_preference": test_preference
    })
    print(result.to_json())
