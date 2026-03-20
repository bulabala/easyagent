"""
智能简历筛选系统 - 数据库初始化脚本
执行此脚本将创建所有数据库表和预配置数据
"""
import asyncio
from sqlalchemy import text
from database.connection import db_manager
from database.models import JobType, Base
from core.config import settings


def init_database():
    """初始化数据库（同步方式）"""
    print("🚀 开始初始化数据库...")
    
    # 1. 初始化同步引擎并创建表
    db_manager.init_sync_engine()
    print("✅ 数据库表创建完成")
    
    # 2. 插入预配置岗位类型
    with db_manager.SessionLocal() as session:
        # 检查是否已有数据
        count = session.query(JobType).count()
        if count > 0:
            print(f"⚠️  数据库中已有 {count} 个岗位类型，跳过初始化")
            return
        
        # 预配置岗位类型列表
        job_types = [
            JobType(
                name="AI算法工程师",
                category="技术类",
                description="负责人工智能算法研发、模型训练与优化",
                alias="机器学习工程师/深度学习工程师",
                requirements='{"skills": ["Python", "PyTorch", "TensorFlow"], "education": "硕士及以上", "years": 3}'
            ),
            JobType(
                name="Java开发工程师",
                category="技术类",
                description="负责 Java 后端系统设计与开发",
                alias="后端工程师/服务端开发",
                requirements='{"skills": ["Java", "SpringBoot", "MySQL"], "education": "本科及以上", "years": 3}'
            ),
            JobType(
                name="前端开发工程师",
                category="技术类",
                description="负责 Web 前端开发与用户体验优化",
                alias="Web 前端/H5 开发",
                requirements='{"skills": ["JavaScript", "Vue", "React"], "education": "本科及以上", "years": 2}'
            ),
            JobType(
                name="数据分析师",
                category="数据类",
                description="负责数据分析、挖掘与可视化",
                alias="数据运营/商业分析",
                requirements='{"skills": ["SQL", "Python", "Tableau"], "education": "本科及以上", "years": 2}'
            ),
            JobType(
                name="产品经理",
                category="产品类",
                description="负责产品规划、需求分析与产品设计",
                alias="产品专员/产品助理",
                requirements='{"skills": ["Axure", "MindManager", "数据分析"], "education": "本科及以上", "years": 3}'
            ),
            JobType(
                name="销售工程师",
                category="销售类",
                description="负责客户开发与销售目标达成",
                alias="客户经理/业务代表",
                requirements='{"skills": ["客户沟通", "商务谈判", "市场分析"], "education": "大专及以上", "years": 1}'
            ),
        ]
        
        # 批量插入
        session.add_all(job_types)
        session.commit()
        
        print(f"✅ 成功插入 {len(job_types)} 个预配置岗位类型")
        
        # 打印岗位列表
        all_jobs = session.query(JobType).all()
        print("\n📋 预配置岗位列表:")
        for job in all_jobs:
            print(f"  - {job.name} ({job.category})")


async def init_async_database():
    """异步方式初始化数据库（用于 FastAPI 启动时）"""
    print("🚀 [异步] 开始初始化数据库...")
    
    # 初始化异步引擎
    db_manager.init_async_engine()
    
    # 确保表存在
    async with db_manager.async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    print("✅ [异步] 数据库初始化完成")


if __name__ == "__main__":
    # 同步初始化
    init_database()
    
    # 异步初始化测试
    # asyncio.run(init_async_database())
    
    print("\n✨ 数据库初始化完成！")
    print(f"📁 SQLite 数据库路径：{settings.sqlite_db_path}")
    print(f"📁 ChromaDB 数据路径：{settings.chroma_db_path}")
