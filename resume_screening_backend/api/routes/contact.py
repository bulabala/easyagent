"""
智能简历筛选系统 - 联系候选人 API 路由
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List, Any
from datetime import datetime

router = APIRouter(prefix="/api/v1/contact", tags=["联系候选人"])


class ContactRequest(BaseModel):
    """联系候选人请求模型"""
    task_id: str = Field(..., description="任务 ID")
    candidate_ids: List[str] = Field(..., description="候选人 ID 列表")
    interview_time_slots: List[str] = Field(..., description="面试时间槽列表（ISO 格式）")
    position: str = Field(..., description="职位名称")


class ContactResponse(BaseModel):
    """联系候选人响应模型"""
    code: int = Field(default=200)
    msg: str = Field(default="success")
    data: Dict[str, Any] = Field(default={})


@router.post("/batch", response_model=ContactResponse, summary="批量联系候选人")
async def contact_candidates_batch(request: ContactRequest):
    """
    批量联系候选人（发送邮件 + 安排面试）
    
    Args:
        request: 联系请求
        
    Returns:
        联系结果
    """
    from api.routes.screening import task_storage
    
    if request.task_id not in task_storage:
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
        from tools.send_email import send_email_tool
        from tools.schedule_interview import schedule_interview_tool
        
        # 初始化工具列表
        tools = [
            parse_jd_tool,
            hard_filter_tool,
            semantic_match_tool,
            score_rank_tool,
            generate_report_tool,
            send_email_tool,
            schedule_interview_tool
        ]
        
        # 创建智能体
        agent = ResumeScreeningAgent(tools=tools)
        
        # 恢复任务上下文
        if task_storage[request.task_id].get("result"):
            agent.memory.add("screening_results", task_storage[request.task_id]["result"])
        
        # 执行批量联系
        results = agent.contact_candidates(
            candidate_ids=request.candidate_ids,
            interview_time_slots=request.interview_time_slots,
            position=request.position
        )
        
        # 更新任务存储
        task_storage[request.task_id]["contact_results"] = results
        task_storage[request.task_id]["updated_at"] = datetime.now().isoformat()
        
        return ContactResponse(
            code=200,
            msg="批量联系完成",
            data={"results": results}
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"批量联系失败：{str(e)}",
                "data": None
            }
        )


@router.post("/email", response_model=ContactResponse, summary="发送单个邮件")
async def send_candidate_email(
    to_email: str = Field(..., description="收件人邮箱"),
    subject: str = Field(..., description="邮件主题"),
    body: str = Field(..., description="邮件正文"),
    html: bool = Field(default=False, description="是否为 HTML 格式")
):
    """
    发送单个邮件
    
    Args:
        to_email: 收件人邮箱
        subject: 邮件主题
        body: 邮件正文
        html: 是否为 HTML 格式
        
    Returns:
        发送结果
    """
    try:
        from tools.send_email import send_email_tool
        
        result = send_email_tool.execute(
            to_email=to_email,
            subject=subject,
            body=body,
            html=html
        )
        
        return ContactResponse(
            code=200,
            msg="邮件已发送",
            data=result
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "msg": f"邮件发送失败：{str(e)}",
                "data": None
            }
        )
