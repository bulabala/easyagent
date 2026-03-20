"""
智能简历筛选系统 - SQLite 数据库模型定义
基于 SQLAlchemy ORM（异步支持）
"""
from sqlalchemy import Column, String, Integer, Boolean, Float, Text, ForeignKey, DateTime, Index, UniqueConstraint, CheckConstraint
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime

Base = declarative_base()


class HRUser(Base):
    """HR用户表"""
    __tablename__ = "hr_users"
    
    id = Column(String(36), primary_key=True, comment="HR用户 ID(UUID)")
    username = Column(String(50), unique=True, nullable=False, index=True, comment="用户名")
    email = Column(String(100), unique=True, nullable=False, index=True, comment="邮箱")
    phone = Column(String(20), comment="电话")
    company = Column(String(100), comment="公司")
    department = Column(String(100), comment="部门")
    position = Column(String(100), comment="职位")
    is_active = Column(Boolean, default=True, comment="是否启用")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), comment="更新时间")
    
    __table_args__ = (
        Index('idx_username', 'username'),
        Index('idx_email', 'email'),
    )


class JobType(Base):
    """岗位类型表"""
    __tablename__ = "job_types"
    
    id = Column(Integer, primary_key=True, autoincrement=True, comment="岗位类型 ID")
    name = Column(String(100), unique=True, nullable=False, comment="岗位名称")
    category = Column(String(50), comment="岗位类别（如技术类/销售类）")
    description = Column(Text, comment="岗位描述模板")
    alias = Column(String(100), comment="岗位别名")
    requirements = Column(Text, comment="岗位要求（JSON 格式）")
    is_active = Column(Boolean, default=True, comment="是否启用")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), comment="创建时间")
    
    __table_args__ = (
        Index('idx_name', 'name'),
        Index('idx_category', 'category'),
    )


class ResumeMetadata(Base):
    """简历元数据表"""
    __tablename__ = "resume_metadata"
    
    resume_id = Column(String(64), primary_key=True, comment="简历唯一 ID")
    file_name = Column(String(255), nullable=False, comment="原始文件名")
    file_path = Column(String(512), nullable=False, comment="文件存储路径")
    source_channel = Column(String(50), comment="简历来源渠道（上传/网站投递等）")
    
    # 基础信息
    name = Column(String(100), nullable=False, comment="姓名")
    email = Column(String(100), index=True, comment="邮箱")
    phone = Column(String(20), comment="电话")
    
    # 硬条件字段
    work_years = Column(Integer, default=0, comment="工作年限", index=True)
    education = Column(String(20), comment="学历", index=True)
    major = Column(String(100), comment="专业", index=True)
    current_company = Column(String(100), comment="当前公司")
    current_position = Column(String(100), comment="当前职位")
    
    # 技能与经历
    skills = Column(Text, comment="技能列表(JSON 数组)")
    work_experience = Column(Text, comment="工作经历摘要")
    project_experience = Column(Text, comment="项目经验摘要")
    publications = Column(Text, comment="论文/专利")
    competitions = Column(Text, comment="竞赛获奖")
    
    # 薪资与地点
    expected_salary_min = Column(Integer, comment="期望薪资下限")
    expected_salary_max = Column(Integer, comment="期望薪资上限")
    current_location = Column(String(100), comment="当前地点")
    preferred_location = Column(String(100), comment="期望工作地点")
    
    # 解析信息
    parsed_at = Column(DateTime(timezone=True), server_default=func.now(), comment="解析时间")
    parser_version = Column(String(20), comment="解析器版本")
    file_hash = Column(String(64), unique=True, comment="文件哈希 (用于去重)", index=True)
    
    __table_args__ = (
        Index('idx_education_workyears', 'education', 'work_years'),
        Index('idx_major_education', 'major', 'education'),
    )


class HRHardPreference(Base):
    """HR 硬条件偏好表"""
    __tablename__ = "hr_hard_preferences"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    hr_id = Column(String(36), ForeignKey("hr_users.id", ondelete="CASCADE"), nullable=False, comment="HR用户 ID")
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="CASCADE"), nullable=False, comment="岗位类型 ID")
    
    # 教育偏好
    prefer_education = Column(String(20), comment="偏好学历")
    edu_confidence = Column(Float, default=0.0, comment="置信度 (0-1)")
    
    # 工作年限偏好
    prefer_work_years = Column(Integer, comment="偏好工作年限")
    year_confidence = Column(Float, default=0.0, comment="置信度 (0-1)")
    
    # 专业偏好
    prefer_major = Column(String(100), comment="偏好专业")
    major_confidence = Column(Float, default=0.0, comment="置信度")
    
    # 其他硬条件
    prefer_companies = Column(Text, comment="偏好公司列表 (JSON 数组)")
    prefer_industries = Column(Text, comment="偏好行业列表 (JSON 数组)")
    
    # 统计信息
    sample_size = Column(Integer, default=0, comment="样本数量")
    last_behavior_at = Column(DateTime(timezone=True), comment="最近一次行为时间")
    
    # 元数据
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    __table_args__ = (
        UniqueConstraint('hr_id', 'job_type_id', name='uq_hr_jobtype'),
        Index('idx_hr_hard_hr_id', 'hr_id'),
        Index('idx_hr_hard_job_type_id', 'job_type_id'),
    )


class HRSemanticPreference(Base):
    """HR 语义偏好表"""
    __tablename__ = "hr_semantic_preferences"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    hr_id = Column(String(36), ForeignKey("hr_users.id", ondelete="CASCADE"), nullable=False)
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="CASCADE"), nullable=False)
    
    # 语义描述
    preference_description = Column(Text, comment="自然语言偏好描述")
    
    # 偏好技能
    top_prefer_skills = Column(Text, comment="偏好技能列表 (JSON 数组)")
    high_score_keywords = Column(Text, comment="高分关键词列表 (JSON 数组)")
    priority_items = Column(Text, comment="优先条件列表 (JSON 数组)")
    
    # 推断信息
    inference_method = Column(String(50), comment="推断方法")
    last_inferred_at = Column(DateTime(timezone=True), comment="最后推断时间")
    
    # 元数据
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    __table_args__ = (
        UniqueConstraint('hr_id', 'job_type_id', name='uq_hr_jobtype_semantic'),
        Index('idx_hr_semantic_hr_id', 'hr_id'),
        Index('idx_hr_semantic_job_type_id', 'job_type_id'),
    )


class HRDimensionWeight(Base):
    """HR 评分维度权重表"""
    __tablename__ = "hr_dimension_weights"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    hr_id = Column(String(36), ForeignKey("hr_users.id", ondelete="CASCADE"), nullable=False)
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="CASCADE"), nullable=False)
    
    # 四维权重
    semantic_match_weight = Column(Float, default=0.35, comment="软条件语义匹配权重")
    memory_match_weight = Column(Float, default=0.25, comment="语义记忆匹配权重")
    resume_quality_weight = Column(Float, default=0.15, comment="简历质量权重")
    user_priority_weight = Column(Float, default=0.25, comment="用户重点要求权重")
    
    # 调整信息
    last_adjusted_at = Column(DateTime(timezone=True), comment="最后调整时间")
    adjustment_reason = Column(String(255), comment="调整原因")
    
    # 元数据
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    __table_args__ = (
        UniqueConstraint('hr_id', 'job_type_id', name='uq_hr_jobtype_weight'),
        Index('idx_hr_weight_hr_id', 'hr_id'),
        Index('idx_hr_weight_job_type_id', 'job_type_id'),
        CheckConstraint(
            'ABS(semantic_match_weight + memory_match_weight + resume_quality_weight + user_priority_weight - 1.0) < 0.0001',
            name='chk_weights_sum'
        ),
    )


class JobMarketDemand(Base):
    """岗位市场需求表"""
    __tablename__ = "job_market_demands"
    
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="CASCADE"), primary_key=True)
    
    # 市场共性硬条件
    common_education = Column(String(20), comment="市场普遍学历要求")
    common_years = Column(Integer, comment="市场普遍工作年限")
    common_salary_range = Column(Text, comment="市场普遍薪资范围 (JSON)")
    
    # 市场共性技能
    common_skills = Column(Text, comment="高频技能列表 (JSON 数组)")
    common_priorities = Column(Text, comment="高频加分项 (JSON 数组)")
    
    # 市场描述
    market_description = Column(Text, comment="市场需求自然语言描述")
    
    # 统计信息
    contributing_hrs = Column(Integer, default=0, comment="贡献的 HR 数量")
    data_freshness_score = Column(Float, default=0.0, comment="数据新鲜度评分")
    
    # 版本控制
    update_version = Column(Integer, default=1, comment="版本号")
    last_mined_at = Column(DateTime(timezone=True), comment="最后挖掘时间")
    
    # 元数据
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class HRBehavior(Base):
    """HR 行为历史表"""
    __tablename__ = "hr_behaviors"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    hr_id = Column(String(36), ForeignKey("hr_users.id", ondelete="CASCADE"), nullable=False)
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="CASCADE"), nullable=False)
    
    # 行为信息
    behavior_type = Column(String(20), nullable=False, comment="行为类型 (filter/score/hire/view/delete/reject)", index=True)
    resume_id = Column(String(64), ForeignKey("resume_metadata.resume_id", ondelete="CASCADE"), nullable=False)
    
    # 行为上下文
    screening_request = Column(Text, comment="筛选请求文本")
    hard_criteria = Column(Text, comment="硬条件字典 (JSON)")
    soft_criteria = Column(Text, comment="软条件文本")
    
    # 行为结果
    score_value = Column(Float, comment="评分值")
    hire_decision = Column(Boolean, comment="是否录用")
    view_duration = Column(Integer, comment="查看时长 (秒)")
    
    # 简历快照
    resume_meta_snapshot = Column(Text, comment="简历元数据快照 (JSON)")
    
    # 时间信息
    behavior_time = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    
    __table_args__ = (
        Index('idx_hr_jobtype_behavior', 'hr_id', 'job_type_id', 'behavior_type'),
        Index('idx_behavior_time', 'behavior_time'),
    )


class ScreeningTask(Base):
    """筛选任务表"""
    __tablename__ = "screening_tasks"
    
    task_id = Column(String(36), primary_key=True, comment="任务 ID(UUID)")
    hr_id = Column(String(36), ForeignKey("hr_users.id", ondelete="CASCADE"), nullable=False)
    job_type_id = Column(Integer, ForeignKey("job_types.id", ondelete="SET NULL"))
    
    # 任务信息
    user_request = Column(Text, nullable=False, comment="用户筛选请求文本")
    parsed_request = Column(Text, comment="解析后的请求 (JSON)")
    
    # 执行状态
    status = Column(String(20), default="pending", nullable=False, comment="状态 (pending/processing/completed/failed)", index=True)
    progress = Column(Integer, default=0, comment="进度百分比")
    
    # 结果统计
    total_resumes = Column(Integer, comment="总简历数")
    hard_filtered_count = Column(Integer, comment="硬过滤后数量")
    semantic_matched_count = Column(Integer, comment="语义匹配后数量")
    final_ranked_count = Column(Integer, comment="最终排序数量")
    
    # 结果存储
    result_summary = Column(Text, comment="结果摘要")
    top_candidate_ids = Column(Text, comment="Top 候选人 ID 列表 (JSON)")
    
    # 错误信息
    error_message = Column(Text, comment="错误消息")
    error_stack_trace = Column(Text, comment="错误堆栈")
    
    # 时间信息
    started_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    completed_at = Column(DateTime(timezone=True), comment="完成时间")
