"""
智能简历筛选系统 - 语义记忆推断与挖掘层
从 HR 行为历史中自动推断偏好，从多 HR 数据挖掘市场需求
"""
from typing import Dict, List, Optional, Any
import json
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_
from openai import OpenAI

from database.models import HRBehavior, ResumeMetadata, HRHardPreference, HRSemanticPreference
from core.config import settings


class SemanticMemoryInference:
    """语义记忆推断与挖掘类"""
    
    def __init__(self, storage):
        self.storage = storage
        
        # 初始化 LLM 客户端
        self.llm_client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url
        )
        
        # 时间衰减系数
        self.time_decay_factor = settings.time_decay_factor
    
    # ==================== HR偏好自动推断 ====================
    def infer_hr_preference(self, session: Session, hr_id: str, job_type_id: int) -> Dict[str, Any]:
        """
        从 HR 行为历史中自动推断偏好
        :param session: 数据库会话
        :param hr_id: HR用户 ID
        :param job_type_id: 岗位类型 ID
        :return: 推断出的完整偏好（硬条件 + 语义 + 权重）
        """
        # 1. 获取 HR 行为历史
        behaviors = self.storage.get_hr_behaviors(session, hr_id, job_type_id, limit=settings.inference_sample_size)
        
        if not behaviors:
            # 冷启动：返回默认偏好
            return self._get_default_preference()
        
        # 2. 硬条件偏好推断（统计）
        hard_pref = self._infer_hard_preference_from_behaviors(behaviors)
        
        # 3. 语义偏好推断（LLM 抽象）
        semantic_pref = self._infer_semantic_preference_from_behaviors(session, behaviors)
        
        # 4. 评分权重推断
        dimension_weights = self._infer_dimension_weights(behaviors)
        
        # 5. 组装完整偏好
        fused_preference = {
            "hard_preference": hard_pref,
            "semantic_preference": semantic_pref,
            "dimension_weights": dimension_weights
        }
        
        return fused_preference
    
    def _infer_hard_preference_from_behaviors(self, behaviors: List[HRBehavior]) -> Dict[str, Any]:
        """从行为推断硬条件偏好（统计方法）"""
        # 筛选有效行为（score/hire/filter）
        valid_behaviors = [b for b in behaviors if b.behavior_type in ["score", "hire", "filter"]]
        if not valid_behaviors:
            return {}
        
        # 统计教育背景
        edu_stats = {}
        year_stats = {}
        major_stats = {}
        
        for behavior in valid_behaviors:
            # 时间衰减：越新的行为权重越高
            behavior_time = behavior.behavior_time
            days_ago = (datetime.now() - behavior_time).days if behavior_time.tzinfo is None else \
                       (datetime.now() - behavior_time.replace(tzinfo=None)).days
            weight = self.time_decay_factor ** (days_ago / 30)  # 按月衰减
            
            # 解析简历快照
            meta_snapshot = json.loads(behavior.resume_meta_snapshot) if behavior.resume_meta_snapshot else {}
            
            # 统计教育
            education = meta_snapshot.get("education", "")
            if education:
                edu_stats[education] = edu_stats.get(education, 0) + weight
            
            # 统计工作年限
            work_years = meta_snapshot.get("work_years", 0)
            if work_years > 0:
                year_stats[work_years] = year_stats.get(work_years, 0) + weight
            
            # 统计专业
            major = meta_snapshot.get("major", "")
            if major:
                major_stats[major] = major_stats.get(major, 0) + weight
        
        # 确定偏好（最高权重）
        prefer_education = max(edu_stats.items(), key=lambda x: x[1])[0] if edu_stats else None
        edu_confidence = edu_stats[prefer_education] / sum(edu_stats.values()) if edu_stats else 0.0
        
        prefer_work_years = max(year_stats.items(), key=lambda x: x[1])[0] if year_stats else None
        year_confidence = year_stats[prefer_work_years] / sum(year_stats.values()) if year_stats else 0.0
        
        prefer_major = max(major_stats.items(), key=lambda x: x[1])[0] if major_stats else None
        major_confidence = major_stats[prefer_major] / sum(major_stats.values()) if major_stats else 0.0
        
        return {
            "prefer_education": prefer_education,
            "edu_confidence": round(edu_confidence, 2),
            "prefer_work_years": prefer_work_years,
            "year_confidence": round(year_confidence, 2),
            "prefer_major": prefer_major,
            "major_confidence": round(major_confidence, 2)
        }
    
    def _infer_semantic_preference_from_behaviors(self, session: Session, 
                                                   behaviors: List[HRBehavior]) -> Dict[str, Any]:
        """从行为推断语义偏好（LLM 抽象）"""
        # 筛选高分/录用行为
        high_value_behaviors = [b for b in behaviors if b.behavior_type in ["score", "hire"]]
        if not high_value_behaviors:
            return {}
        
        # 提取简历关键信息
        resume_texts = []
        for behavior in high_value_behaviors:
            meta_snapshot = json.loads(behavior.resume_meta_snapshot) if behavior.resume_meta_snapshot else {}
            resume_text = f"""
姓名：{meta_snapshot.get('name', '')}
技能：{', '.join(json.loads(meta_snapshot.get('skills', '[]')) or [])}
项目经验：{meta_snapshot.get('project_experience', '')}
论文/竞赛：{meta_snapshot.get('publications', '')}/{meta_snapshot.get('competitions', '')}
HR行为：{behavior.behavior_type}
评分：{behavior.score_value}
"""
            resume_texts.append(resume_text)
        
        # LLM 提示词：抽象 HR偏好
        prompt = f"""
请分析以下 HR 为某岗位筛选/录用的高分简历，提取该 HR 的招聘偏好：
1. 输出一句话简洁描述 HR 的核心偏好；
2. 列出 HR 最关注的 3-5 个技能；
3. 列出 HR 最看重的 2-3 个加分关键词（如论文、竞赛、大厂经验）。

输出格式（严格 JSON）：
{{
  "preference_description": "一句话描述",
  "top_prefer_skills": ["技能 1", "技能 2", "技能 3"],
  "high_score_keywords": ["关键词 1", "关键词 2"]
}}

简历列表：
{chr(10).join(resume_texts)}
"""
        
        try:
            # 调用 LLM
            response = self.llm_client.chat.completions.create(
                model=settings.llm_model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            
            # 解析 LLM 输出
            content = response.choices[0].message.content.strip()
            llm_result = json.loads(content)
            
            return {
                "preference_description": llm_result.get("preference_description", ""),
                "top_prefer_skills": llm_result.get("top_prefer_skills", []),
                "high_score_keywords": llm_result.get("high_score_keywords", []),
                "inference_method": "llm_abstract"
            }
        except Exception as e:
            print(f"LLM 推断失败：{e}")
            return {}
    
    def _infer_dimension_weights(self, behaviors: List[HRBehavior]) -> Dict[str, float]:
        """推断评分维度权重"""
        # 简单逻辑：若 HR 频繁关注论文/竞赛，则提高 user_priority 权重
        priority_behavior_count = sum(
            1 for b in behaviors
            if b.resume_meta_snapshot and any(k in b.resume_meta_snapshot 
                                             for k in ["论文", "竞赛", "获奖"])
        )
        total_behavior_count = len(behaviors)
        
        if total_behavior_count == 0:
            return settings.dimension_weights
        
        # 调整 user_priority 权重
        priority_ratio = priority_behavior_count / total_behavior_count
        user_priority_weight = min(0.4, settings.default_user_priority_weight + priority_ratio * 0.15)
        
        # 降低 semantic_match 权重以补偿
        semantic_match_weight = settings.default_semantic_match_weight - (user_priority_weight - settings.default_user_priority_weight)
        
        return {
            "semantic_match": round(semantic_match_weight, 2),
            "memory_match": settings.default_memory_match_weight,
            "resume_quality": settings.default_resume_quality_weight,
            "user_priority": round(user_priority_weight, 2)
        }
    
    # ==================== 市场需求挖掘 ====================
    def mine_job_market_demand(self, session: Session, job_type_id: int) -> Dict[str, Any]:
        """
        挖掘特定岗位的市场共同需求
        :param session: 数据库会话
        :param job_type_id: 岗位类型 ID
        :return: 市场需求数据
        """
        # 1. 获取所有 HR 该岗位的偏好
        all_hr_prefs = session.query(HRHardPreference, HRSemanticPreference).join(
            HRSemanticPreference,
            and_(
                HRHardPreference.hr_id == HRSemanticPreference.hr_id,
                HRHardPreference.job_type_id == HRSemanticPreference.job_type_id
            )
        ).filter(HRHardPreference.job_type_id == job_type_id).all()
        
        if not all_hr_prefs:
            # 冷启动：返回默认模板
            return self._get_default_market_demand()
        
        # 2. 统计高频技能和加分项
        skill_stats = {}
        priority_stats = {}
        education_stats = {}
        year_stats = {}
        
        for hard_pref, semantic_pref in all_hr_prefs:
            # 统计教育
            if hard_pref.prefer_education:
                education_stats[hard_pref.prefer_education] = education_stats.get(hard_pref.prefer_education, 0) + 1
            
            # 统计工作年限
            if hard_pref.prefer_work_years:
                year_stats[hard_pref.prefer_work_years] = year_stats.get(hard_pref.prefer_work_years, 0) + 1
            
            # 统计技能
            if semantic_pref.top_prefer_skills:
                skills = json.loads(semantic_pref.top_prefer_skills) if isinstance(semantic_pref.top_prefer_skills, str) else semantic_pref.top_prefer_skills
                for skill in skills:
                    skill_stats[skill] = skill_stats.get(skill, 0) + 1
            
            # 统计加分项
            if semantic_pref.high_score_keywords:
                keywords = json.loads(semantic_pref.high_score_keywords) if isinstance(semantic_pref.high_score_keywords, str) else semantic_pref.high_score_keywords
                for kw in keywords:
                    priority_stats[kw] = priority_stats.get(kw, 0) + 1
        
        # 3. 筛选高频技能（前 10）和加分项（前 5）
        common_skills = [s for s, _ in sorted(skill_stats.items(), key=lambda x: x[1], reverse=True)[:10]]
        common_priorities = [p for p, _ in sorted(priority_stats.items(), key=lambda x: x[1], reverse=True)[:5]]
        
        # 4. LLM 生成市场需求描述
        common_edu = max(education_stats.items(), key=lambda x: x[1])[0] if education_stats else "本科及以上"
        common_years = max(year_stats.items(), key=lambda x: x[1])[0] if year_stats else 3
        
        prompt = f"""
请基于以下统计数据，总结该岗位的市场共同需求（输出一句话）：
- 普遍学历：{common_edu}
- 普遍工作年限：{common_years}年
- 高频技能：{', '.join(common_skills[:5])}
- 高频加分项：{', '.join(common_priorities[:3])}

市场需求描述：
"""
        
        try:
            response = self.llm_client.chat.completions.create(
                model=settings.llm_model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            market_description = response.choices[0].message.content.strip()
        except:
            market_description = f"该岗位市场普遍要求{common_edu}学历，{common_years}年经验，熟练掌握{', '.join(common_skills[:3])}。"
        
        return {
            "common_education": common_edu,
            "common_years": common_years,
            "common_skills": common_skills,
            "common_priorities": common_priorities,
            "market_description": market_description,
            "contributing_hrs": len(all_hr_prefs)
        }
    
    # ==================== 辅助方法 ====================
    def _get_default_preference(self) -> Dict[str, Any]:
        """冷启动默认偏好"""
        return {
            "hard_preference": {},
            "semantic_preference": {
                "preference_description": "",
                "top_prefer_skills": [],
                "high_score_keywords": []
            },
            "dimension_weights": settings.dimension_weights
        }
    
    def _get_default_market_demand(self) -> Dict[str, Any]:
        """冷启动默认市场需求"""
        return {
            "common_education": "本科及以上",
            "common_years": 3,
            "common_skills": [],
            "common_priorities": [],
            "market_description": "该岗位无明确市场共性需求，建议参考 HR 个人偏好筛选。",
            "contributing_hrs": 0
        }
    
    # ==================== 偏好融合 ====================
    def fuse_preference(self, hr_preference: Optional[Dict[str, Any]], 
                       market_demand: Dict[str, Any]) -> Dict[str, Any]:
        """
        融合 HR 个人偏好和市场需求
        :param hr_preference: HR 个人偏好（可为 None）
        :param market_demand: 市场需求
        :return: 融合后的偏好
        """
        if not hr_preference:
            # 无 HR偏好，仅使用市场需求
            return {
                "fused_description": market_demand["market_description"],
                "fused_skills": market_demand["common_skills"],
                "fused_priorities": market_demand["common_priorities"],
                "weights": settings.dimension_weights
            }
        
        # 融合逻辑：HR偏好占 70%，市场需求占 30%
        hr_semantic = hr_preference.get("semantic_preference", {})
        
        fused_skills = list(set(
            hr_semantic.get("top_prefer_skills", []) + market_demand.get("common_skills", [])
        ))
        
        fused_priorities = list(set(
            hr_semantic.get("high_score_keywords", []) + market_demand.get("common_priorities", [])
        ))
        
        fused_description = f"""
HR 个人偏好：{hr_semantic.get('preference_description', '无')}
市场共同需求：{market_demand['market_description']}
融合结论：该岗位筛选应优先满足{', '.join(fused_priorities[:3]) or '岗位要求'}，核心技能需掌握{', '.join(fused_skills[:5]) or '相关技能'}。
""".strip()
        
        return {
            "fused_description": fused_description,
            "fused_skills": fused_skills,
            "fused_priorities": fused_priorities,
            "weights": hr_preference.get("dimension_weights", settings.dimension_weights)
        }
