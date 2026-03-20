"""
智能简历筛选系统 - 筛选相关 API 路由
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional
import uuid
from datetime import datetime

router = APIRouter(prefix="/api/v1/screening", tags=["筛选管理"])

# 全局任务存储（生产环境应使用 Redis/数据库）
task_storage: Dict[str, Dict[str, Any]] = {}


class ScreeningRequest(BaseModel):
    """筛选请求模型"""
    jd_text: str = Field(..., description="岗位描述文本", min_length=10)
    hr_id: Optional[str] = Field(None, description="HR 用户 ID")
    job_type_id: Optional[int] = Field(None, description="岗位类型 ID")
    top_k: int = Field(default=10, description="返回 TOP K 个候选人", ge=1, le=100)


class ScreeningResponse(BaseModel):
    """筛选响应模型"""
    code: int = Field(default=200, description="响应码")
    msg: str = Field(default="success", description="响应消息")
    data: Dict[str, Any] = Field(default={}, description="响应数据")


@router.post("/start", response_model=ScreeningResponse, summary="启动简历筛选")
async def start_screening(request: ScreeningRequest, background_tasks: BackgroundTasks):
    """
    启动简历筛选任务（异步）
    
    Args:
        request: 筛选请求
        background_tasks: 后台任务
        
    Returns:
        任务 ID
    """
    try:
        # 生成任务 ID
        task_id = str(uuid.uuid4())
        
        # 初始化任务存储
        task_storage[task_id] = {
            "task_id": task_id,
            "status": "processing",
            "request": request.dict(),
            "result": None,
            "error": None,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
        
        # 在后台执行筛选
        async def run_screening_task():
            try:
                from agents.resume_screening_agent import ResumeScreeningAgent
                from tools.parse_jd import parse_jd_tool
                from tools.hard_filter import hard_filter_tool
                from tools.semantic_match import semantic_match_tool
                from tools.score_rank import score_rank_tool
                from tools.generate_report import generate_report_tool
                
                # 初始化工具列表
                tools = [
                    parse_jd_tool,
                    hard_filter_tool,
                    semantic_match_tool,
                    score_rank_tool,
                    generate_report_tool
                ]
                
                # 创建智能体实例
                agent = ResumeScreeningAgent(tools=tools)
                
                # 执行筛选
                result = agent.run_screening(
                    user_request=request.jd_text,
                    hr_id=request.hr_id,
                    job_type_id=request.job_type_id
                )
                
                # 更新任务状态
                task_storage[task_id]["status"] = "completed"
                task_storage[task_id]["result"] = result
                task_storage[task_id]["updated_at"] = datetime.now().isoformat()
                
            except Exception as e:
                task_storage[task_id]["status"] = "failed"
                task_storage[task_id]["error"] = str(e)
                task_storage[task_id]["updated_at"] = datetime.now().isoformat()
        
        # 添加后台任务
        background_tasks.add_task(run_screening_task)
        
        return ScreeningResponse(
            code=200,
            msg="筛选任务已启动",
            data={"task_id": task_id}
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"筛选任务启动失败：{str(e)}",
                "data": None
            }
        )


@router.get("/status/{task_id}", response_model=ScreeningResponse, summary="查询任务状态")
async def get_screening_status(task_id: str):
    """
    查询筛选任务状态
    
    Args:
        task_id: 任务 ID
        
    Returns:
        任务状态信息
    """
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={
                "code": 404,
                "msg": f"任务 ID 不存在：{task_id}",
                "data": None
            }
        )
    
    task = task_storage[task_id]
    
    return ScreeningResponse(
        code=200,
        msg="查询成功",
        data={
            "task_id": task["task_id"],
            "status": task["status"],
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
            "error": task["error"],
            "result_summary": {
                "total_resumes": task["result"]["summary"]["total_resumes"] if task["result"] else 0,
                "semantic_matched": task["result"]["summary"]["semantic_matched"] if task["result"] else 0,
                "final_ranked": task["result"]["summary"]["final_ranked"] if task["result"] else 0
            } if task["result"] else None
        }
    )


@router.get("/result/{task_id}", response_model=ScreeningResponse, summary="获取筛选结果")
async def get_screening_result(task_id: str):
    """
    获取筛选完整结果
    
    Args:
        task_id: 任务 ID
        
    Returns:
        完整筛选结果
    """
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={
                "code": 404,
                "msg": f"任务 ID 不存在：{task_id}",
                "data": None
            }
        )
    
    task = task_storage[task_id]
    
    if task["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail={
                "code": 400,
                "msg": f"任务尚未完成，当前状态：{task['status']}",
                "data": None
            }
        )
    
    return ScreeningResponse(
        code=200,
        msg="查询成功",
        data=task["result"]
    )


@router.post("/adjust", response_model=ScreeningResponse, summary="手动调整结果")
async def adjust_result(task_id: str, resume_id: str, action: str, score: Optional[float] = None):
    """
    手动调整筛选结果
    
    Args:
        task_id: 任务 ID
        resume_id: 简历 ID
        action: 操作类型（remove/adjust_score）
        score: 调整后的评分（仅 adjust_score 时必填）
        
    Returns:
        更新后的结果
    """
    if task_id not in task_storage:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "msg": f"任务 ID 不存在", "data": None}
        )
    
    try:
        from agents.resume_screening_agent import ResumeScreeningAgent
        from tools.parse_jd import parse_jd_tool
        from tools.hard_filter import hard_filter_tool
        from tools.semantic_match import semantic_match_tool
        from tools.score_rank import score_rank_tool
        from tools.generate_report import generate_report_tool
        
        # 重建智能体（从任务存储中恢复上下文）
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
        final_result = agent.adjust_screening_result(resume_id, action, score)
        
        # 更新任务存储
        task_storage[task_id]["result"] = final_result
        task_storage[task_id]["updated_at"] = datetime.now().isoformat()
        
        return ScreeningResponse(
            code=200,
            msg="调整成功",
            data=final_result
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"调整结果失败：{str(e)}",
                "data": None
            }
        )
