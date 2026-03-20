"""
分析报告生成工具 - 基于 easy_agents Tool 基类重构
基于 LLM 生成自然语言的候选人分析报告
"""
from typing import Dict, List, Optional, Any
import sys
import os

# 确保能导入 easy_agents 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter,tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from openai import OpenAI
from core.config import settings
from functools import wraps



class GenerateReportTool(Tool):
    """
    分析报告生成工具
    
    基于 LLM 生成自然语言的候选人分析报告，支持多种报告类型
    """
    
    def __init__(self):
        super().__init__(
            name="generate_report",
            description="基于候选人评分数据生成自然语言分析报告",
            expandable=False
        )
        
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="scored_candidates",
                type="array",
                description="评分后的候选人列表",
                required=True
            ),
            ToolParameter(
                name="job_info",
                type="object",
                description="职位信息（可选）",
                required=False,
                default=None
            ),
            ToolParameter(
                name="report_type",
                type="string",
                description="报告类型（summary/detailed/compare）",
                required=False,
                default="summary"
            )
        ]
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行报告生成
        
        Args:
            parameters: 参数字典，包含 scored_candidates、job_info、report_type
            
        Returns:
            ToolResponse: 生成的分析报告
        """
        scored_candidates = parameters.get("scored_candidates", [])
        job_info = parameters.get("job_info", None)
        report_type = parameters.get("report_type", "summary")
        
        # 参数校验
        if not scored_candidates or len(scored_candidates) == 0:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="候选人列表不能为空"
            )
        
        try:
            # 构建报告内容
            prompt = self._build_prompt(scored_candidates, job_info, report_type)
            
            response = self.client.chat.completions.create(
                model=settings.llm_model_id,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=2000
            )
            
            report = response.choices[0].message.content
            
            return ToolResponse.success(
                text=f"成功生成{report_type}类型分析报告",
                data={
                    "report": report,
                    "report_type": report_type,
                    "candidate_count": len(scored_candidates)
                },
                context={
                    "job_info": job_info,
                    "prompt_length": len(prompt)
                }
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"报告生成失败：{str(e)}"
            )
    
    def _get_system_prompt(self) -> str:
        """获取系统提示词"""
        return """你是一个专业的招聘顾问，擅长分析候选人数据并生成专业的评估报告。

请根据提供的候选人评分数据，生成一份结构清晰、语言专业的分析报告。

报告要求：
1. 使用客观、专业的语言
2. 突出候选人的优势和特点
3. 提供具体的数据支持
4. 给出明确的推荐意见
5. 避免歧视性或主观性评价"""
    
    def _build_prompt(
        self,
        candidates: List[Dict[str, Any]],
        job_info: Optional[Dict[str, Any]],
        report_type: str
    ) -> str:
        """构建用户提示词"""
        prompt_parts = []
        
        # 添加职位信息
        if job_info:
            job_title = job_info.get("job_title", "未知职位")
            prompt_parts.append(f"## 招聘职位\n{job_title}\n")
        
        # 添加候选人数据
        prompt_parts.append("## 候选人数据\n")
        
        for i, candidate in enumerate(candidates[:10], 1):
            parts = [
                f"**排名 {i}: {candidate.get('name', 'Unknown')}**",
                f"- 总分：{candidate['total_score']:.2f}",
                f"- 语义匹配：{candidate['scores']['semantic_match']:.2f}",
                f"- 偏好匹配：{candidate['scores']['memory_match']:.2f}",
                f"- 简历质量：{candidate['scores']['resume_quality']:.2f}",
                f"- 重点要求：{candidate['scores']['user_priority']:.2f}"
            ]
            
            if candidate.get("education"):
                parts.append(f"- 学历：{candidate['education']}")
            if candidate.get("work_years"):
                parts.append(f"- 工作年限：{candidate['work_years']}年")
            if candidate.get("skills"):
                skills = candidate["skills"]
                if isinstance(skills, list):
                    parts.append(f"- 技能：{', '.join(skills[:5])}")
            
            prompt_parts.append("\n".join(parts))
        
        # 添加统计信息
        if len(candidates) > 0:
            scores = [c["total_score"] for c in candidates]
            avg_score = sum(scores) / len(scores)
            prompt_parts.append(f"\n## 整体统计\n")
            prompt_parts.append(f"- 候选人总数：{len(candidates)}")
            prompt_parts.append(f"- 平均分：{avg_score:.2f}")
            prompt_parts.append(f"- 最高分：{max(scores):.2f}")
            prompt_parts.append(f"- 最低分：{min(scores):.2f}")
        
        # 指定报告类型
        report_types = {
            "summary": "请生成一份简要的总结报告，重点介绍前 3 名候选人的核心优势和推荐录用理由。",
            "detailed": "请生成一份详细的分析报告，对每位候选人进行全面评估，包括优势、不足和风险提示。",
            "compare": "请生成一份对比分析报告，重点对比前 5 名候选人在各维度的差异，并给出排序建议。"
        }
        
        prompt_parts.append(f"\n## 报告要求\n{report_types.get(report_type, report_types['summary'])}")
        
        return "\n".join(prompt_parts)
    
    @tool_action("recommendation_letter", "为特定候选人生成推荐信")
    def generate_recommendation_letter(
        self,
        candidate: Dict[str, Any],
        job_info: Dict[str, Any]
    ) -> str:
        """
        为特定候选人生成推荐信
        
        Args:
            candidate: 单个候选人信息
            job_info: 职位信息
            
        Returns:
            推荐信文本
        """
        prompt = f"""请为以下候选人写一封推荐信：

**候选人信息：**
- 姓名：{candidate.get('name', 'Unknown')}
- 学历：{candidate.get('education')}
- 工作年限：{candidate.get('work_years')}年
- 技能：{', '.join(candidate.get('skills', [])[:5])}
- 总分：{candidate['total_score']:.2f}

**申请职位：** {job_info.get('job_title', 'Unknown')}

请用专业、正面的语言写一封 200-300 字的推荐信，突出候选人的优势和与职位的匹配度。"""
        
        try:
            response = self.client.chat.completions.create(
                model=settings.llm_model_id,
                messages=[
                    {"role": "system", "content": "你是一位专业的招聘经理，擅长撰写推荐信。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            raise Exception(f"推荐信生成失败：{str(e)}")
    
    @tool_action("rejection_email", "生成拒信模板")
    def generate_rejection_email(
        self,
        candidate: Dict[str, Any],
        job_info: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        生成拒信模板
        
        Args:
            candidate: 候选人信息
            job_info: 职位信息
            
        Returns:
            拒信邮件字典（subject 和 body）
        """
        subject = f"关于{job_info.get('job_title', '')}职位的申请回复 - {candidate.get('name', '')}"
        
        body = f"""尊敬的{candidate.get('name', '候选人')}：

您好！

非常感谢您申请{job_info.get('company', '我们公司')}的{job_info.get('job_title', '')}职位，也感谢您在面试过程中付出的时间和精力。

经过慎重考虑，我们认为您的背景和经验与该职位的要求略有差距。因此，我们很遗憾地通知您，此次无法为您提供这个职位。

您的简历已存入我们的人才库，未来如有更匹配的职位，我们会主动与您联系。祝您职业发展顺利！

此致
敬礼

{job_info.get('company', '公司')}招聘团队"""
        
        return {
            "subject": subject,
            "body": body
        }


# 全局工具实例
generate_report_tool = GenerateReportTool()


if __name__ == "__main__":
    # 测试代码
    test_candidates = [
        {
            "name": "张三",
            "total_score": 88.5,
            "scores": {
                "semantic_match": 90.0,
                "memory_match": 85.0,
                "resume_quality": 88.0,
                "user_priority": 92.0
            },
            "education": "硕士",
            "work_years": 5,
            "skills": ["Python", "TensorFlow", "LLM"]
        }
    ]
    
    test_job_info = {"job_title": "AI 算法工程师"}
    
    result = generate_report_tool.run({
        "scored_candidates": test_candidates,
        "job_info": test_job_info,
        "report_type": "summary"
    })
    print(result.to_json())
