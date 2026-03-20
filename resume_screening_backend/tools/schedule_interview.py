"""
面试日程生成工具 - 基于 easy_agents Tool 基类重构
生成结构化的面试日程安排数据
"""
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode


class ScheduleInterviewTool(Tool):
    """
    面试日程生成工具
    
    为候选人生成面试日程安排，支持 ICS 日历文件生成
    """
    
    DEFAULT_INTERVIEW_DURATION = 60  # 默认面试时长（分钟）
    DEFAULT_BREAK_DURATION = 15  # 默认休息时长（分钟）
    
    def __init__(self):
        super().__init__(
            name="schedule_interview",
            description="为候选人生成面试日程安排",
            expandable=False
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="candidates",
                type="array",
                description="候选人列表",
                required=True
            ),
            ToolParameter(
                name="time_slots",
                type="array",
                description="可用时间槽列表，每个包含 date, start_time, end_time",
                required=True
            ),
            ToolParameter(
                name="interviewers",
                type="array",
                description="面试官列表（可选）",
                required=False,
                default=None
            ),
            ToolParameter(
                name="duration_minutes",
                type="integer",
                description="每个面试的时长（分钟）",
                required=False,
                default=60
            )
        ]
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行面试日程生成
        
        Args:
            parameters: 参数字典，包含 candidates、time_slots、interviewers、duration_minutes
            
        Returns:
            ToolResponse: 日程安排列表
        """
        candidates = parameters.get("candidates", [])
        time_slots = parameters.get("time_slots", [])
        interviewers = parameters.get("interviewers", None)
        duration_minutes = parameters.get("duration_minutes", self.DEFAULT_INTERVIEW_DURATION)
        
        # 参数校验
        if not candidates or not isinstance(candidates, list):
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="候选人列表不能为空"
            )
        
        if not time_slots or not isinstance(time_slots, list):
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="时间槽列表不能为空"
            )
        
        try:
            schedules = []
            slot_index = 0
            break_duration = timedelta(minutes=self.DEFAULT_BREAK_DURATION)
            
            for i, candidate in enumerate(candidates):
                if slot_index >= len(time_slots):
                    schedules.append({
                        "candidate": candidate,
                        "status": "unscheduled",
                        "reason": "无可用时间槽"
                    })
                    continue
                
                time_slot = time_slots[slot_index]
                
                slot_start = self._parse_datetime(
                    time_slot["date"], 
                    time_slot["start_time"]
                )
                slot_end = self._parse_datetime(
                    time_slot["date"], 
                    time_slot["end_time"]
                )
                
                slot_duration = slot_end - slot_start
                if slot_duration < timedelta(minutes=duration_minutes):
                    schedules.append({
                        "candidate": candidate,
                        "status": "unscheduled",
                        "reason": f"时间槽{slot_index + 1}时长不足"
                    })
                    slot_index += 1
                    continue
                
                interview_start = slot_start
                interview_end = slot_start + timedelta(minutes=duration_minutes)
                
                schedule = {
                    "candidate_id": candidate.get("resume_id"),
                    "candidate_name": candidate.get("name"),
                    "candidate_email": candidate.get("email"),
                    "candidate_phone": candidate.get("phone"),
                    
                    "interview_date": time_slot["date"],
                    "interview_start": interview_start.strftime("%Y-%m-%d %H:%M"),
                    "interview_end": interview_end.strftime("%Y-%m-%d %H:%M"),
                    "duration_minutes": duration_minutes,
                    
                    "location": time_slot.get("location", "待定"),
                    "interview_type": time_slot.get("type", "现场面试"),
                    "interviewers": interviewers or [],
                    
                    "status": "scheduled",
                    "notes": f"第{i + 1}场面试"
                }
                
                schedules.append(schedule)
                
                next_slot_start = interview_end + break_duration
                if next_slot_start >= slot_end:
                    slot_index += 1
            
            scheduled_count = sum(1 for s in schedules if s["status"] == "scheduled")
            unscheduled_count = len(schedules) - scheduled_count
            
            return ToolResponse.success(
                text=f"成功安排 {scheduled_count}/{len(schedules)} 场面试",
                data={
                    "schedules": schedules,
                    "count": len(schedules),
                    "scheduled_count": scheduled_count,
                    "unscheduled_count": unscheduled_count
                },
                context={
                    "duration_minutes": duration_minutes,
                    "time_slots_used": slot_index
                }
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"日程生成失败：{str(e)}"
            )
    
    def _parse_datetime(self, date_str: str, time_str: str) -> datetime:
        """解析日期时间字符串"""
        try:
            dt_str = f"{date_str} {time_str}"
            return datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
        except Exception as e:
            raise Exception(f"时间格式解析失败：{str(e)}")
    
    @tool_action("generate_ics", "生成 iCalendar (.ics) 格式文件")
    def generate_calendar_ics(
        self,
        schedule: Dict[str, Any],
        company_name: str = "公司"
    ) -> str:
        """
        生成 iCalendar (.ics) 格式文件内容
        
        Args:
            schedule: 单个日程安排
            company_name: 公司名称
            
        Returns:
            ICS 文件内容
        """
        dt_start = datetime.strptime(schedule["interview_start"], "%Y-%m-%d %H:%M")
        dt_end = datetime.strptime(schedule["interview_end"], "%Y-%m-%d %H:%M")
        
        dtstart = dt_start.strftime("%Y%m%dT%H%M%S")
        dtend = dt_end.strftime("%Y%m%dT%H%M%S")
        dtstamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        
        ics_content = f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//{company_name}//面试安排//CN
CALSCALE:GREGORIAN
METHOD:PUBLISH
BEGIN:VEVENT
UID:interview-{schedule["candidate_id"]}@{company_name.replace(" ", "")}
DTSTAMP:{dtstamp}
DTSTART:{dtstart}
DTEND:{dtend}
SUMMARY:面试 - {schedule["candidate_name"]}
DESCRIPTION:候选人：{schedule["candidate_name"]}\\n职位面试\\n地点：{schedule["location"]}
LOCATION:{schedule["location"]}
ORGANIZER;CN={company_name}:mailto:hr@{company_name}.com
ATTENDEE;CN={schedule["candidate_name"]};RSVP=TRUE:mailto:{schedule["candidate_email"]}
STATUS:CONFIRMED
SEQUENCE:0
END:VEVENT
END:VCALENDAR"""
        
        return ics_content
    
    @tool_action("availability_summary", "获取日程可用性摘要")
    def get_availability_summary(
        self,
        schedules: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        获取日程可用性摘要
        
        Args:
            schedules: 日程安排列表
            
        Returns:
            摘要统计信息
        """
        total = len(schedules)
        scheduled = sum(1 for s in schedules if s["status"] == "scheduled")
        unscheduled = total - scheduled
        
        summary = {
            "total_candidates": total,
            "scheduled_count": scheduled,
            "unscheduled_count": unscheduled,
            "schedule_rate": f"{(scheduled / total * 100):.1f}%" if total > 0 else "0%"
        }
        
        by_date = {}
        for schedule in schedules:
            if schedule["status"] == "scheduled":
                date = schedule["interview_date"]
                if date not in by_date:
                    by_date[date] = 0
                by_date[date] += 1
        
        summary["by_date"] = by_date
        
        return summary


# 全局工具实例
schedule_interview_tool = ScheduleInterviewTool()


if __name__ == "__main__":
    # 测试代码
    test_candidates = [
        {
            "resume_id": "res_001",
            "name": "张三",
            "email": "zhangsan@example.com",
            "phone": "13800138000"
        }
    ]
    
    test_time_slots = [
        {
            "date": "2024-03-25",
            "start_time": "09:00",
            "end_time": "12:00",
            "location": "会议室 A",
            "type": "现场面试"
        }
    ]
    
    result = schedule_interview_tool.run({
        "candidates": test_candidates,
        "time_slots": test_time_slots,
        "duration_minutes": 60
    })
    print(result.to_json())
