"""
智能简历筛选系统 - 候选人相关 API 路由
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

router = APIRouter(prefix="/api/v1/candidates", tags=["候选人管理"])


class CandidateResponse(BaseModel):
    """候选人响应模型"""
    code: int = Field(default=200)
    msg: str = Field(default="success")
    data: Optional[Dict[str, Any]] = Field(default={})


@router.get("/{resume_id}", response_model=CandidateResponse, summary="获取候选人详情")
async def get_candidate_detail(resume_id: str, task_id: str):
    """
    获取候选人详细信息
    
    Args:
        resume_id: 简历 ID
        task_id: 任务 ID（用于查找上下文）
        
    Returns:
        候选人详细信息
    """
    # 从任务存储中查找
    from api.routes.screening import task_storage
    
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "msg": f"任务 ID 不存在", "data": None}
        )
    
    task = task_storage[task_id]
    
    if not task.get("result"):
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "msg": "任务结果不存在", "data": None}
        )
    
    # 查找候选人
    candidates = task["result"].get("candidates", [])
    candidate = next((c for c in candidates if c.get("resume_id") == resume_id), None)
    
    if not candidate:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "msg": f"候选人不存在：{resume_id}", "data": None}
        )
    
    return CandidateResponse(
        code=200,
        msg="查询成功",
        data=candidate
    )


@router.post("/{resume_id}/adjust-score", response_model=CandidateResponse, summary="调整候选人评分")
async def adjust_candidate_score(resume_id: str, task_id: str, score: float = Field(..., ge=0, le=100)):
    """
    调整候选人评分
    
    Args:
        resume_id: 简历 ID
        task_id: 任务 ID
        score: 调整后的评分（0-100）
        
    Returns:
        更新后的结果
    """
    from api.routes.screening import task_storage
    from agents.resume_screening_agent import ResumeScreeningAgent
    from tools.parse_jd import parse_jd_tool
    from tools.hard_filter import hard_filter_tool
    from tools.semantic_match import semantic_match_tool
    from tools.score_rank import score_rank_tool
    from tools.generate_report import generate_report_tool
    
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "msg": f"任务 ID 不存在", "data": None}
        )
    
    try:
        # 重建智能体
        tools = [
            parse_jd_tool,
            hard_filter_tool,
            semantic_match_tool,
            score_rank_tool,
            generate_report_tool
        ]
        
        agent = ResumeScreeningAgent(tools=tools)
        
        # 恢复任务上下文
        if task_storage[task_id].get("result"):
            agent.memory.add("screening_results", task_storage[task_id]["result"])
        
        # 执行调整
        final_result = agent.adjust_screening_result(resume_id, "adjust_score", score)
        
        # 更新任务存储
        task_storage[task_id]["result"] = final_result
        
        return CandidateResponse(
            code=200,
            msg="评分已更新",
            data=final_result
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"调整评分失败：{str(e)}",
                "data": None
            }
        )


@router.delete("/{resume_id}", response_model=CandidateResponse, summary="移除候选人")
async def remove_candidate(resume_id: str, task_id: str):
    """
    移除候选人（标记为删除）
    
    Args:
        resume_id: 简历 ID
        task_id: 任务 ID
        
    Returns:
        更新后的结果
    """
    from api.routes.screening import task_storage
    from agents.resume_screening_agent import ResumeScreeningAgent
    from tools.parse_jd import parse_jd_tool
    from tools.hard_filter import hard_filter_tool
    from tools.semantic_match import semantic_match_tool
    from tools.score_rank import score_rank_tool
    from tools.generate_report import generate_report_tool
    
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "msg": f"任务 ID 不存在", "data": None}
        )
    
    try:
        # 重建智能体
        tools = [
            parse_jd_tool,
            hard_filter_tool,
            semantic_match_tool,
            score_rank_tool,
            generate_report_tool
        ]
        
        agent = ResumeScreeningAgent(tools=tools)
        
        # 恢复任务上下文
        if task_storage[task_id].get("result"):
            agent.memory.add("screening_results", task_storage[task_id]["result"])
        
        # 执行移除
        final_result = agent.adjust_screening_result(resume_id, "remove")
        
        # 更新任务存储
        task_storage[task_id]["result"] = final_result
        
        return CandidateResponse(
            code=200,
            msg="候选人已移除",
            data=final_result
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"移除候选人失败：{str(e)}",
                "data": None
            }
        )
