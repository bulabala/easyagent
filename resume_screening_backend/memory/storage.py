"""
智能简历筛选系统 - 语义记忆存储层实现
基于 SQLite（结构化数据） + ChromaDB（向量数据）
"""
from typing import Dict, List, Optional, Any
import json
import chromadb
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import and_

from database.models import (
    HRHardPreference,
    HRSemanticPreference,
    HRDimensionWeight,
    JobMarketDemand,
    HRBehavior
)
from core.config import settings


class SemanticMemoryStorage:
    """语义记忆存储管理类"""
    
    def __init__(self):
        # 初始化 ChromaDB 客户端
        self.chroma_client = chromadb.PersistentClient(path=settings.chroma_db_path)
        
        # 创建/获取集合
        self.hr_preference_col = self.chroma_client.get_or_create_collection(
            "hr_preference_vectors",
            metadata={"description": "HR偏好向量"}
        )
        self.job_market_col = self.chroma_client.get_or_create_collection(
            "job_market_vectors",
            metadata={"description": "岗位市场需求向量"}
        )
        self.resume_col = self.chroma_client.get_or_create_collection(
            "resume_vectors",
            metadata={"description": "简历向量"}
        )
    
    # ==================== HR硬条件偏好存储 ====================
    def save_hr_hard_preference(self, session: Session, hr_pref: HRHardPreference) -> None:
        """保存 HR 硬条件偏好到 SQLite"""
        session.merge(hr_pref)  # merge 支持插入或更新
        session.commit()
    
    def get_hr_hard_preference(self, session: Session, hr_id: str, job_type_id: int) -> Optional[HRHardPreference]:
        """从 SQLite 获取 HR 硬条件偏好"""
        return session.query(HRHardPreference).filter(
            and_(
                HRHardPreference.hr_id == hr_id,
                HRHardPreference.job_type_id == job_type_id
            )
        ).first()
    
    # ==================== HR语义偏好存储 ====================
    def save_hr_semantic_preference(self, session: Session, hr_pref: HRSemanticPreference) -> None:
        """保存 HR 语义偏好到 SQLite"""
        session.merge(hr_pref)
        session.commit()
    
    def get_hr_semantic_preference(self, session: Session, hr_id: str, job_type_id: int) -> Optional[HRSemanticPreference]:
        """从 SQLite 获取 HR 语义偏好"""
        return session.query(HRSemanticPreference).filter(
            and_(
                HRSemanticPreference.hr_id == hr_id,
                HRSemanticPreference.job_type_id == job_type_id
            )
        ).first()
    
    # ==================== HR评分权重存储 ====================
    def save_hr_dimension_weight(self, session: Session, hr_weight: HRDimensionWeight) -> None:
        """保存 HR 评分权重到 SQLite"""
        session.merge(hr_weight)
        session.commit()
    
    def get_hr_dimension_weight(self, session: Session, hr_id: str, job_type_id: int) -> Optional[HRDimensionWeight]:
        """从 SQLite 获取 HR 评分权重"""
        return session.query(HRDimensionWeight).filter(
            and_(
                HRDimensionWeight.hr_id == hr_id,
                HRDimensionWeight.job_type_id == job_type_id
            )
        ).first()
    
    # ==================== 市场需求存储 ====================
    def save_job_market_demand(self, session: Session, market_demand: JobMarketDemand) -> None:
        """保存岗位市场需求到 SQLite"""
        session.merge(market_demand)
        session.commit()
    
    def get_job_market_demand(self, session: Session, job_type_id: int) -> Optional[JobMarketDemand]:
        """从 SQLite 获取岗位市场需求"""
        return session.query(JobMarketDemand).filter(
            JobMarketDemand.job_type_id == job_type_id
        ).first()
    
    # ==================== HR行为存储 ====================
    def save_hr_behavior(self, session: Session, behavior: HRBehavior) -> None:
        """保存 HR 行为记录到 SQLite"""
        session.add(behavior)
        session.commit()
    
    def get_hr_behaviors(self, session: Session, hr_id: str, job_type_id: int, limit: int = 50) -> List[HRBehavior]:
        """获取 HR 行为历史（用于偏好推断）"""
        return session.query(HRBehavior).filter(
            and_(
                HRBehavior.hr_id == hr_id,
                HRBehavior.job_type_id == job_type_id
            )
        ).order_by(HRBehavior.behavior_time.desc()).limit(limit).all()
    
    # ==================== ChromaDB 向量操作 ====================
    def store_hr_preference_vector(self, hr_id: str, job_type_id: int, 
                                    embedding: List[float], metadata: Dict[str, Any]) -> None:
        """存储 HR偏好向量到 ChromaDB"""
        vector_id = f"hr_{hr_id}_job_{job_type_id}"
        
        self.hr_preference_col.upsert(
            ids=[vector_id],
            embeddings=[embedding],
            metadatas=[{**metadata, "last_updated": datetime.now().isoformat()}]
        )
    
    def get_hr_preference_vector(self, hr_id: str, job_type_id: int) -> Optional[Dict[str, Any]]:
        """从 ChromaDB 获取 HR偏好向量"""
        vector_id = f"hr_{hr_id}_job_{job_type_id}"
        result = self.hr_preference_col.get(ids=[vector_id], include=["embeddings", "metadatas"])
        
        if result["embeddings"]:
            return {
                "embedding": result["embeddings"][0],
                "metadata": result["metadatas"][0]
            }
        return None
    
    def store_job_market_vector(self, job_type_id: int, embedding: List[float], 
                                 metadata: Dict[str, Any]) -> None:
        """存储岗位市场需求向量到 ChromaDB"""
        vector_id = f"market_job_{job_type_id}"
        
        self.job_market_col.upsert(
            ids=[vector_id],
            embeddings=[embedding],
            metadatas=[{**metadata, "last_mined": datetime.now().isoformat()}]
        )
    
    def get_job_market_vector(self, job_type_id: int) -> Optional[Dict[str, Any]]:
        """从 ChromaDB 获取岗位市场需求向量"""
        vector_id = f"market_job_{job_type_id}"
        result = self.job_market_col.get(ids=[vector_id], include=["embeddings", "metadatas"])
        
        if result["embeddings"]:
            return {
                "embedding": result["embeddings"][0],
                "metadata": result["metadatas"][0]
            }
        return None
    
    def store_resume_vector(self, resume_id: str, embedding: List[float], 
                            metadata: Dict[str, Any]) -> None:
        """存储简历向量到 ChromaDB"""
        self.resume_col.upsert(
            ids=[resume_id],
            embeddings=[embedding],
            metadatas=[metadata]
        )
    
    def search_similar_resumes(self, query_embedding: List[float], 
                               filter_metadata: Optional[Dict[str, Any]] = None,
                               top_k: int = 10) -> List[Dict[str, Any]]:
        """在 ChromaDB 中搜索相似简历"""
        where_clause = None
        if filter_metadata:
            # 构建 ChromaDB where 条件
            where_clause = {"$and": []}
            for key, value in filter_metadata.items():
                if isinstance(value, list):
                    where_clause["$and"].append({key: {"$in": value}})
                else:
                    where_clause["$and"].append({key: {"$eq": value}})
        
        results = self.resume_col.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
            include=["distances", "metadatas"]
        )
        
        # 处理结果
        matched_resumes = []
        if results["ids"] and results["ids"][0]:
            for idx, resume_id in enumerate(results["ids"][0]):
                matched_resumes.append({
                    "resume_id": resume_id,
                    "distance": results["distances"][0][idx],
                    "metadata": results["metadatas"][0][idx]
                })
        
        return matched_resumes
