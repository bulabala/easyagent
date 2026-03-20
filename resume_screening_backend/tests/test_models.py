"""
测试数据库模型模块
"""
import pytest
import sys
import os
from datetime import datetime

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.models import (
    HRUser,
    JobType,
    ResumeMetadata,
    HRHardPreference,
    HRSemanticPreference,
    HRDimensionWeight,
    JobMarketDemand,
    HRBehavior,
    ScreeningTask
)


class TestDatabaseModels:
    """测试数据库模型类"""
    
    def test_hr_user_creation(self):
        """测试 HR用户创建"""
        hr = HRUser(
            id="hr_001",
            username="test_hr",
            email="hr@example.com",
            company="测试公司",
            department="技术部",
            is_active=True  # 显式设置默认值
        )
        
        assert hr.id == "hr_001"
        assert hr.username == "test_hr"
        assert hr.email == "hr@example.com"
        assert hr.is_active is True
    
    def test_job_type_creation(self):
        """测试岗位类型创建"""
        job = JobType(
            name="AI 算法工程师",
            category="技术类",
            description="负责 AI 算法研发",
            alias="机器学习工程师",
            is_active=True  # 显式设置默认值
        )
        
        assert job.name == "AI 算法工程师"
        assert job.category == "技术类"
        assert job.is_active is True
    
    def test_resume_metadata_creation(self):
        """测试简历元数据创建"""
        resume = ResumeMetadata(
            resume_id="res_001",
            file_name="张三_简历.pdf",
            file_path="./data/resumes/res_001.pdf",
            source_channel="上传",
            name="张三",
            work_years=3,
            education="硕士",
            major="计算机科学"
        )
        
        assert resume.resume_id == "res_001"
        assert resume.work_years == 3
        assert resume.education == "硕士"
    
    def test_hr_hard_preference_creation(self):
        """测试 HR 硬条件偏好创建"""
        pref = HRHardPreference(
            hr_id="hr_001",
            job_type_id=1,
            prefer_education="硕士及以上",
            edu_confidence=0.85,
            prefer_work_years=3,
            year_confidence=0.75
        )
        
        assert pref.hr_id == "hr_001"
        assert pref.job_type_id == 1
        assert pref.edu_confidence == 0.85
    
    def test_hr_semantic_preference_creation(self):
        """测试 HR 语义偏好创建"""
        pref = HRSemanticPreference(
            hr_id="hr_001",
            job_type_id=1,
            preference_description="喜欢有 LLM 项目经验的候选人",
            inference_method="llm_abstract"
        )
        
        assert pref.preference_description == "喜欢有 LLM 项目经验的候选人"
        assert pref.inference_method == "llm_abstract"
    
    def test_hr_dimension_weight_creation(self):
        """测试评分权重创建"""
        weight = HRDimensionWeight(
            hr_id="hr_001",
            job_type_id=1,
            semantic_match_weight=0.35,
            memory_match_weight=0.25,
            resume_quality_weight=0.15,
            user_priority_weight=0.25
        )
        
        # 验证权重和为 1
        total = (weight.semantic_match_weight + 
                weight.memory_match_weight + 
                weight.resume_quality_weight + 
                weight.user_priority_weight)
        assert abs(total - 1.0) < 0.0001
    
    def test_job_market_demand_creation(self):
        """测试市场需求创建"""
        demand = JobMarketDemand(
            job_type_id=1,
            common_education="本科及以上",
            common_years=3,
            contributing_hrs=5
        )
        
        assert demand.job_type_id == 1
        assert demand.common_education == "本科及以上"
        assert demand.contributing_hrs == 5
    
    def test_hr_behavior_creation(self):
        """测试 HR 行为创建"""
        behavior = HRBehavior(
            hr_id="hr_001",
            job_type_id=1,
            behavior_type="score",
            resume_id="res_001",
            score_value=85.5
        )
        
        assert behavior.hr_id == "hr_001"
        assert behavior.behavior_type == "score"
        assert behavior.score_value == 85.5
    
    def test_screening_task_creation(self):
        """测试筛选任务创建"""
        task = ScreeningTask(
            task_id="task_001",
            hr_id="hr_001",
            job_type_id=1,
            user_request="招聘 AI 算法工程师",
            status="pending",
            progress=0  # 显式设置默认值
        )
        
        assert task.task_id == "task_001"
        assert task.status == "pending"
        assert task.progress == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
