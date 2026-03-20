"""
测试面试日程生成工具
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.schedule_interview import ScheduleInterviewTool, schedule_interview


class TestScheduleInterviewTool:
    """测试面试日程生成工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = ScheduleInterviewTool()
        
        # 准备测试数据
        self.sample_candidates = [
            {
                "resume_id": "res_001",
                "name": "张三",
                "email": "zhangsan@example.com",
                "phone": "13800138000"
            },
            {
                "resume_id": "res_002",
                "name": "李四",
                "email": "lisi@example.com",
                "phone": "13900139000"
            }
        ]
        
        self.sample_time_slots = [
            {
                "date": "2024-03-20",
                "start_time": "09:00",
                "end_time": "12:00",
                "location": "会议室 A",
                "type": "现场面试"
            },
            {
                "date": "2024-03-20",
                "start_time": "14:00",
                "end_time": "17:00",
                "location": "会议室 B",
                "type": "视频面试"
            }
        ]
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "schedule_interview"
        assert "面试日程" in self.tool.description
        assert self.tool.DEFAULT_INTERVIEW_DURATION == 60
    
    def test_empty_candidates(self):
        """测试空候选人列表"""
        from core.exceptions import ToolException
        
        with pytest.raises(ToolException):
            self.tool.execute([], self.sample_time_slots)
    
    def test_empty_time_slots(self):
        """测试空时间槽列表"""
        from core.exceptions import ToolException
        
        with pytest.raises(ToolException):
            self.tool.execute(self.sample_candidates, [])
    
    def test_schedule_generation(self):
        """测试日程生成"""
        schedules = self.tool.execute(
            self.sample_candidates,
            self.sample_time_slots
        )
        
        # 验证返回结构
        assert isinstance(schedules, list)
        assert len(schedules) > 0
        
        for schedule in schedules:
            if schedule["status"] == "scheduled":
                assert "candidate_id" in schedule
                assert "candidate_name" in schedule
                assert "interview_date" in schedule
                assert "interview_start" in schedule
                assert "interview_end" in schedule
                assert "duration_minutes" in schedule
                assert "location" in schedule
    
    def test_custom_duration(self):
        """测试自定义面试时长"""
        schedules = self.tool.execute(
            self.sample_candidates,
            self.sample_time_slots,
            duration_minutes=90
        )
        
        for schedule in schedules:
            if schedule["status"] == "scheduled":
                assert schedule["duration_minutes"] == 90
    
    def test_datetime_parsing(self):
        """测试时间解析"""
        dt = self.tool._parse_datetime("2024-03-20", "09:00")
        
        assert dt.year == 2024
        assert dt.month == 3
        assert dt.day == 20
        assert dt.hour == 9
        assert dt.minute == 0
    
    def test_invalid_datetime(self):
        """测试无效时间格式"""
        from core.exceptions import ToolException
        
        with pytest.raises(ToolException):
            self.tool._parse_datetime("invalid-date", "09:00")
    
    def test_generate_calendar_ics(self):
        """测试生成 ICS 日历文件"""
        schedule = {
            "candidate_id": "res_001",
            "candidate_name": "张三",
            "candidate_email": "zhangsan@example.com",
            "interview_start": "2024-03-20 09:00",
            "interview_end": "2024-03-20 10:00",
            "location": "会议室 A"
        }
        
        ics_content = self.tool.generate_calendar_ics(schedule, "某某公司")
        
        # 验证 ICS 格式
        assert "BEGIN:VCALENDAR" in ics_content
        assert "VERSION:2.0" in ics_content
        assert "BEGIN:VEVENT" in ics_content
        assert "张三" in ics_content
        assert "END:VCALENDAR" in ics_content
    
    def test_availability_summary(self):
        """测试可用性摘要"""
        schedules = [
            {"status": "scheduled"},
            {"status": "scheduled"},
            {"status": "unscheduled"}
        ]
        
        summary = self.tool.get_availability_summary(schedules)
        
        assert summary["total_candidates"] == 3
        assert summary["scheduled_count"] == 2
        assert summary["unscheduled_count"] == 1
        assert "schedule_rate" in summary
    
    def test_convenience_function(self):
        """测试便捷函数"""
        assert callable(schedule_interview)
        
        # 测试异常处理
        from core.exceptions import ToolException
        with pytest.raises(ToolException):
            schedule_interview([], self.sample_time_slots)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
