"""
JD 解析工具 - 基于 easy_agents Tool 基类重构
"""
from typing import Dict, Any, List
from pydantic import BaseModel
import json
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from core.config import settings
from openai import OpenAI


class ParseJDTool(Tool):
    """
    JD 解析工具
    
    基于 LLM 从职位描述中提取结构化信息
    """
    
    def __init__(self):
        super().__init__(
            name="parse_jd",
            description="解析岗位描述文本，返回结构化的 JD 需求（含领域、技能、年限、学历等）",
            expandable=False
        )
        
        # 初始化 LLM 客户端
        self.llm_client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="jd_text",
                type="string",
                description="职位描述文本",
                required=True
            )
        ]
    
    @tool_action("extract_info", "从 JD 文本中提取结构化信息")
    def _extract_info(self, jd_text: str) -> Dict[str, Any]:
        """
        从 JD 文本中提取结构化信息
        
        Args:
            jd_text: 职位描述文本
            
        Returns:
            结构化 JD 信息字典
        """
        prompt = f"""请严格按照以下 JSON Schema 解析岗位描述文本，仅返回 JSON 结果：

{{
  "job_title": "职位名称",
  "work_years": {{"min": 最小工作年限，"max": 最大工作年限}},
  "education": {{"required": ["学历要求列表"], "preferred": ["偏好学历列表"]}},
  "skills": {{"required": ["必备技能列表"], "preferred": ["偏好技能列表"]}},
  "major_requirements": ["专业要求列表"],
  "salary_range": {{"min": 最低薪资，"max": 最高薪资，"currency": "CNY"}}
}}

岗位描述：{jd_text}
"""
        
        try:
            response = self.llm_client.chat.completions.create(
                model=settings.llm_model_id,
                messages=[
                    {"role": "system", "content": "你是一个专业的招聘需求分析师。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            jd_data = json.loads(response.choices[0].message.content)
            return jd_data
            
        except Exception as e:
            raise Exception(f"JD 解析失败：{str(e)}")
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行 JD 解析
        
        Args:
            parameters: 参数字典，包含 jd_text
            
        Returns:
            ToolResponse: 解析结果
        """
        jd_text = parameters.get("jd_text", "")
        
        if not jd_text or len(jd_text.strip()) < 10:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="JD 文本过短，无法解析有效信息"
            )
        
        try:
            # 调用提取方法
            jd_data = self._extract_info(jd_text)
            
            return ToolResponse.success(
                text=f"成功解析 JD，职位：{jd_data.get('job_title', '未知')}",
                data=jd_data,
                context={"jd_text_length": len(jd_text)}
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=str(e)
            )


# 全局工具实例
parse_jd_tool = ParseJDTool()


if __name__ == "__main__":
    # 测试代码
    test_jd = """
    招聘职位：AI 算法工程师
    岗位要求：
    - 硕士及以上学历，计算机相关专业
    - 3 年以上工作经验
    - 熟悉 Python、TensorFlow、PyTorch
    - 有 LLM 项目经验优先
    - 薪资范围：20-40K
    """
    
    result = parse_jd_tool.run({"jd_text": test_jd})
    print(result.to_json())
