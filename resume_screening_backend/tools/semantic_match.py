"""
语义匹配工具 - 基于 easy_agents Tool 基类重构
基于 ChromaDB 向量检索，实现软条件的语义匹配
"""
from typing import Dict, List, Optional, Any
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
import chromadb
from chromadb.config import Settings as ChromaSettings
from core.config import settings


class SemanticMatchTool(Tool):
    """
    软条件语义匹配工具
    
    基于 ChromaDB 向量检索，在候选简历 ID 范围内进行语义匹配
    """
    
    def __init__(self):
        super().__init__(
            name="semantic_match",
            description="基于向量相似度进行软条件语义匹配，返回 Top K 个匹配的候选人",
            expandable=False
        )
        
        # 初始化 ChromaDB 客户端
        self.client = chromadb.PersistentClient(
            path=settings.chroma_db_path
        )
        
        # 获取或创建简历向量集合
        self.collection = self.client.get_or_create_collection(
            name="resume_vectors",
            metadata={"description": "简历向量集合"}
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="soft_criteria",
                type="string",
                description="软条件文本描述（如'喜欢有 LLM 项目经验的候选人'）",
                required=True
            ),
            ToolParameter(
                name="candidate_ids",
                type="array",
                description="候选简历 ID 列表",
                required=True
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="返回 Top K 个匹配结果",
                required=False,
                default=10
            )
        ]
    
    def _generate_query_vector(self, text: str) -> List[float]:
        """
        生成查询向量
        
        TODO: 集成真实的嵌入模型
        目前使用随机向量作为占位实现
        """
        import numpy as np
        np.random.seed(hash(text) % 2**32)
        return np.random.rand(384).tolist()  # 假设使用 384 维向量
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行语义匹配
        
        Args:
            parameters: 参数字典，包含 soft_criteria、candidate_ids、top_k
            
        Returns:
            ToolResponse: 匹配结果列表
        """
        soft_criteria = parameters.get("soft_criteria", "")
        candidate_ids = parameters.get("candidate_ids", [])
        top_k = parameters.get("top_k", 10)
        
        # 参数校验
        if not soft_criteria or len(soft_criteria.strip()) == 0:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="软条件文本不能为空"
            )
        
        if not candidate_ids or not isinstance(candidate_ids, list):
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="候选简历 ID 列表不能为空"
            )
        
        try:
            # 生成查询向量
            query_vector = self._generate_query_vector(soft_criteria)
            
            # 从 ChromaDB 检索相似简历
            results = self.collection.query(
                query_embeddings=[query_vector],
                ids=candidate_ids,  # 限制在候选 IDs 范围内
                n_results=min(top_k, len(candidate_ids)),
                include=["metadatas", "distances"]
            )
            
            # 处理结果
            matched_results = []
            if results and results['ids'] and len(results['ids'][0]) > 0:
                for i, resume_id in enumerate(results['ids'][0]):
                    distance = results['distances'][0][i] if results['distances'] else 0
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    
                    # 将距离转换为相似度分数（0-1 之间）
                    similarity_score = 1.0 / (1.0 + distance)
                    
                    matched_results.append({
                        "resume_id": resume_id,
                        "match_score": round(similarity_score, 4),
                        "metadata": metadata
                    })
            
            # 按匹配分数降序排序
            matched_results.sort(key=lambda x: x["match_score"], reverse=True)
            
            if not matched_results:
                return ToolResponse.partial(
                    text="未找到匹配的候选人",
                    data={"matches": [], "count": 0},
                    context={
                        "soft_criteria": soft_criteria,
                        "candidate_count": len(candidate_ids)
                    }
                )
            
            return ToolResponse.success(
                text=f"成功匹配 {len(matched_results)} 位候选人",
                data={
                    "matches": matched_results,
                    "count": len(matched_results)
                },
                context={
                    "soft_criteria": soft_criteria,
                    "candidate_count": len(candidate_ids),
                    "top_k": top_k
                }
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"语义匹配失败：{str(e)}"
            )


# 全局工具实例
semantic_match_tool = SemanticMatchTool()


if __name__ == "__main__":
    # 测试代码
    test_params = {
        "soft_criteria": "有 AI 和 LLM 项目经验的候选人",
        "candidate_ids": ["res_001", "res_002", "res_003"],
        "top_k": 5
    }
    
    result = semantic_match_tool.run(test_params)
    print(result.to_json())
