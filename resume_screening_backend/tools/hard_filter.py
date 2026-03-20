"""
硬条件过滤工具 - 基于 easy_agents Tool 基类重构
"""
from typing import Dict, Any, List
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from database.connection import get_db_session
from database.models import ResumeMetadata
from sqlalchemy import and_, or_


class HardFilterTool(Tool):
    """
    硬条件 SQL 过滤工具
    
    根据硬性条件（工作年限、学历、专业等）执行 SQL 查询
    """
    
    def __init__(self):
        super().__init__(
            name="hard_filter",
            description="根据硬性条件执行 SQL 查询，筛选符合条件的简历 ID 列表",
            expandable=False
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="education",
                type="array",
                description="学历要求列表，如 ['本科', '硕士']",
                required=False
            ),
            ToolParameter(
                name="work_years_min",
                type="integer",
                description="最小工作年限",
                required=False
            ),
            ToolParameter(
                name="work_years_max",
                type="integer",
                description="最大工作年限",
                required=False
            ),
            ToolParameter(
                name="major",
                type="array",
                description="专业要求列表",
                required=False
            ),
            ToolParameter(
                name="current_company",
                type="array",
                description="目标公司列表",
                required=False
            ),
            ToolParameter(
                name="skills",
                type="array",
                description="技能要求列表",
                required=False
            )
        ]
    
    def _build_query(self, criteria: Dict[str, Any]):
        """构建 SQLAlchemy 查询"""
        from sqlalchemy import select
        
        query = select(ResumeMetadata.resume_id)
        conditions = []
        
        # 学历过滤
        if "education" in criteria and criteria["education"]:
            education_list = criteria["education"]
            # 处理学历层级
            education_hierarchy = {
                "专科": 1,
                "本科": 2,
                "硕士": 3,
                "博士": 4
            }
            
            # 如果包含"及以上"，转换为范围查询
            if any("及以上" in edu for edu in education_list):
                min_edu = None
                for edu in education_list:
                    if "及以上" in edu:
                        base_edu = edu.replace("及以上", "")
                        min_level = education_hierarchy.get(base_edu, 2)
                        for edu_name, level in education_hierarchy.items():
                            if level >= min_level:
                                conditions.append(ResumeMetadata.education == edu_name)
            else:
                conditions.append(ResumeMetadata.education.in_(education_list))
        
        # 工作年限过滤
        if "work_years_min" in criteria and criteria["work_years_min"]:
            conditions.append(ResumeMetadata.work_years >= criteria["work_years_min"])
        
        if "work_years_max" in criteria and criteria["work_years_max"]:
            conditions.append(ResumeMetadata.work_years <= criteria["work_years_max"])
        
        # 专业过滤
        if "major" in criteria and criteria["major"]:
            major_conditions = []
            for major in criteria["major"]:
                major_conditions.append(ResumeMetadata.major.like(f"%{major}%"))
            conditions.append(or_(*major_conditions))
        
        # 公司过滤
        if "current_company" in criteria and criteria["current_company"]:
            conditions.append(ResumeMetadata.current_company.in_(criteria["current_company"]))
        
        # 技能过滤（JSON 字段 LIKE 匹配）
        if "skills" in criteria and criteria["skills"]:
            skill_conditions = []
            for skill in criteria["skills"]:
                skill_conditions.append(ResumeMetadata.skills.like(f'%"{skill}"%'))
            conditions.append(or_(*skill_conditions))
        
        # 应用所有条件
        if conditions:
            query = query.where(and_(*conditions))
        
        return query
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行硬条件过滤
        
        Args:
            parameters: 过滤条件字典
            
        Returns:
            ToolResponse: 简历 ID 列表
        """
        try:
            with get_db_session() as session:
                # 构建查询
                query = self._build_query(parameters)
                
                # 执行查询
                result = session.execute(query)
                resume_ids = [row[0] for row in result.fetchall()]
                
                if not resume_ids:
                    return ToolResponse.partial(
                        text="无符合硬性条件的简历",
                        data={"resume_ids": [], "count": 0},
                        context={"criteria": parameters}
                    )
                
                return ToolResponse.success(
                    text=f"找到 {len(resume_ids)} 份符合硬条件的简历",
                    data={
                        "resume_ids": resume_ids,
                        "count": len(resume_ids)
                    },
                    context={"criteria": parameters}
                )
                
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"SQL 查询执行失败：{str(e)}"
            )


# 全局工具实例
hard_filter_tool = HardFilterTool()


if __name__ == "__main__":
    # 测试代码
    test_criteria = {
        "education": ["本科", "硕士"],
        "work_years_min": 3,
        "major": ["计算机"]
    }
    
    result = hard_filter_tool.run(test_criteria)
    print(result.to_json())
