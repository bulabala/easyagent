"""
智能简历筛选系统 - 语义记忆服务接口层
对外提供统一的语义记忆调用接口
"""
from typing import Dict, List, Optional, Any
import json
from datetime import datetime
from sqlalchemy.orm import Session
import numpy as np
from openai import OpenAI

from database.models import (
    HRHardPreference,
    HRSemanticPreference,
    HRDimensionWeight,
    JobMarketDemand,
    HRBehavior
)
from memory.storage import SemanticMemoryStorage
from memory.inference import SemanticMemoryInference
from core.config import settings


class ResumeSemanticMemoryService:
    """语义记忆模块对外服务接口"""
    
    def __init__(self):
        self.storage = SemanticMemoryStorage()
        self.inference = SemanticMemoryInference(self.storage)
        
        # LLM 客户端（用于生成向量）
        self.llm_client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url
        )
    
    def get_fused_preference(self, session: Session, hr_id: Optional[str], 
                            job_type_id: int) -> Dict[str, Any]:
        """
        获取融合后的偏好（核心接口）
        :param session: 数据库会话
        :param hr_id: HR用户 ID（可选，None则仅返回市场需求）
        :param job_type_id: 岗位类型 ID
        :return: 融合后的偏好
        """
        # 1. 挖掘/刷新市场需求
        market_demand = self.inference.mine_job_market_demand(session, job_type_id)
        
        # 2. 推断 HR 个人偏好（若有 HR ID）
        hr_preference = None
        if hr_id:
            hr_preference = self.inference.infer_hr_preference(session, hr_id, job_type_id)
            
            # 保存推断结果到数据库
            self._save_inferred_preference(session, hr_id, job_type_id, hr_preference)
        
        # 3. 融合偏好
        fused_pref = self.inference.fuse_preference(hr_preference, market_demand)
        
        # 4. 生成并存储向量
        fused_vector = self._get_text_embedding(fused_pref["fused_description"])
        
        if hr_id:
            self.storage.store_hr_preference_vector(
                hr_id, job_type_id, fused_vector,
                {"description": fused_pref["fused_description"][:500]}
            )
        
        # 5. 保存/更新市场需求
        self._save_market_demand(session, job_type_id, market_demand, fused_vector)
        
        return fused_pref
    
    def save_hr_behavior(self, session: Session, hr_id: str, job_type_id: int,
                        behavior_type: str, resume_id: str, 
                        screening_request: str = None, hard_criteria: dict = None,
                        soft_criteria: str = None, score_value: float = None,
                        hire_decision: bool = None, view_duration: int = None,
                        resume_meta_snapshot: dict = None) -> None:
        """
        保存 HR 行为（触发偏好更新）
        :param session: 数据库会话
        :param hr_id: HR用户 ID
        :param job_type_id: 岗位类型 ID
        :param behavior_type: 行为类型（filter/score/hire/view/delete/reject）
        :param resume_id: 简历 ID
        :param screening_request: 筛选请求文本
        :param hard_criteria: 硬条件字典
        :param soft_criteria: 软条件文本
        :param score_value: 评分值
        :param hire_decision: 是否录用
        :param view_duration: 查看时长
        :param resume_meta_snapshot: 简历元数据快照
        """
        behavior = HRBehavior(
            hr_id=hr_id,
            job_type_id=job_type_id,
            behavior_type=behavior_type,
            resume_id=resume_id,
            screening_request=screening_request,
            hard_criteria=json.dumps(hard_criteria) if hard_criteria else None,
            soft_criteria=soft_criteria,
            score_value=score_value,
            hire_decision=hire_decision,
            view_duration=view_duration,
            resume_meta_snapshot=json.dumps(resume_meta_snapshot) if resume_meta_snapshot else None
        )
        
        self.storage.save_hr_behavior(session, behavior)
    
    def refresh_market_demand(self, session: Session, job_type_id: int) -> Dict[str, Any]:
        """手动刷新岗位市场需求"""
        return self.inference.mine_job_market_demand(session, job_type_id)
    
    # ==================== 私有辅助方法 ====================
    def _save_inferred_preference(self, session: Session, hr_id: str, 
                                  job_type_id: int, preference: Dict[str, Any]) -> None:
        """保存推断出的 HR偏好到数据库"""
        hard_pref_data = preference.get("hard_preference", {})
        semantic_pref_data = preference.get("semantic_preference", {})
        weights = preference.get("dimension_weights", settings.dimension_weights)
        
        # 1. 保存硬条件偏好
        hard_pref = HRHardPreference(
            hr_id=hr_id,
            job_type_id=job_type_id,
            prefer_education=hard_pref_data.get("prefer_education"),
            edu_confidence=hard_pref_data.get("edu_confidence", 0.0),
            prefer_work_years=hard_pref_data.get("prefer_work_years"),
            year_confidence=hard_pref_data.get("year_confidence", 0.0),
            prefer_major=hard_pref_data.get("prefer_major"),
            major_confidence=hard_pref_data.get("major_confidence", 0.0),
            sample_size=settings.inference_sample_size,
            last_behavior_at=datetime.now()
        )
        self.storage.save_hr_hard_preference(session, hard_pref)
        
        # 2. 保存语义偏好
        semantic_pref = HRSemanticPreference(
            hr_id=hr_id,
            job_type_id=job_type_id,
            preference_description=semantic_pref_data.get("preference_description", ""),
            top_prefer_skills=json.dumps(semantic_pref_data.get("top_prefer_skills", [])),
            high_score_keywords=json.dumps(semantic_pref_data.get("high_score_keywords", [])),
            priority_items="[]",  # 可从加分项推导
            inference_method=semantic_pref_data.get("inference_method", "llm_abstract"),
            last_inferred_at=datetime.now()
        )
        self.storage.save_hr_semantic_preference(session, semantic_pref)
        
        # 3. 保存评分权重
        dimension_weight = HRDimensionWeight(
            hr_id=hr_id,
            job_type_id=job_type_id,
            semantic_match_weight=weights["semantic_match"],
            memory_match_weight=weights["memory_match"],
            resume_quality_weight=weights["resume_quality"],
            user_priority_weight=weights["user_priority"],
            last_adjusted_at=datetime.now(),
            adjustment_reason="auto_inference"
        )
        self.storage.save_hr_dimension_weight(session, dimension_weight)
    
    def _save_market_demand(self, session: Session, job_type_id: int, 
                           demand: Dict[str, Any], vector: List[float]) -> None:
        """保存市场需求到数据库"""
        market_demand = JobMarketDemand(
            job_type_id=job_type_id,
            common_education=demand.get("common_education", "本科及以上"),
            common_years=demand.get("common_years", 3),
            common_salary_range="[]",
            common_skills=json.dumps(demand.get("common_skills", [])),
            common_priorities=json.dumps(demand.get("common_priorities", [])),
            market_description=demand.get("market_description", ""),
            contributing_hrs=demand.get("contributing_hrs", 0),
            data_freshness_score=0.9,  # 可基于数据新鲜度计算
            update_version=1,
            last_mined_at=datetime.now()
        )
        
        self.storage.save_job_market_demand(session, market_demand)
        
        # 存储向量
        self.storage.store_job_market_vector(
            job_type_id, vector,
            {"description": demand.get("market_description", "")[:500]}
        )
    
    def _get_text_embedding(self, text: str) -> List[float]:
        """获取文本的向量表示"""
        if not text:
            return []
        
        try:
            response = self.llm_client.embeddings.create(
                input=[text],
                model=settings.llm_embedding_model
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"生成嵌入失败：{e}")
            return []
