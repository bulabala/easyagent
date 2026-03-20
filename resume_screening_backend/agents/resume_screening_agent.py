"""
智能简历筛选系统 - ReAct 智能体实现
基于 easy_agents ReActAgent 基类扩展
"""
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

from easy_agents.agents.react_agent import ReActAgent
from easy_agents.core.llm import EasyAgentLLM
from easy_agents.core.config import Config
from easy_agents.tools.registry import ToolRegistry
from easy_agents.tools.response import ToolResponse

from core.config import settings


class ResumeScreeningAgent(ReActAgent):
    """
    简历筛选 ReAct 智能体
    
    基于 easy_agents ReActAgent 基类扩展，整合 8 个核心工具：
    1. parse_jd - JD 解析
    2. parse_resume - 简历解析
    3. hard_filter - 硬条件过滤
    4. semantic_match - 语义匹配
    5. score_rank - 四维评分排序
    6. generate_report - 报告生成
    7. send_email - 邮件发送
    8. schedule_interview - 面试日程
    
    支持手动调整结果功能
    """
    
    def __init__(
        self,
        llm: Optional[EasyAgentLLM] = None,
        tool_registry: Optional[ToolRegistry] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 10
    ):
        """
        初始化简历筛选智能体
        
        Args:
            llm: LLM 实例（可选，默认使用配置中的设置）
            tool_registry: 工具注册表（可选）
            system_prompt: 自定义系统提示词
            config: 配置对象
            max_steps: 最大执行步数
        """
        # 如果没有提供 LLM，创建默认实例
        if llm is None:
            llm = EasyAgentLLM(
                model_id=settings.llm_model_id,
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key
            )
        
        # 如果没有提供 tool_registry，创建新的并注册工具
        if tool_registry is None:
            tool_registry = ToolRegistry()
            
            # 注册所有工具
            from tools import (
                parse_jd_tool,
                hard_filter_tool,
                semantic_match_tool,
                score_rank_tool,
                generate_report_tool,
                send_email_tool,
                schedule_interview_tool
            )
            
            tool_registry.register_tool(parse_jd_tool)
            tool_registry.register_tool(hard_filter_tool)
            tool_registry.register_tool(semantic_match_tool)
            tool_registry.register_tool(score_rank_tool)
            tool_registry.register_tool(generate_report_tool)
            tool_registry.register_tool(send_email_tool)
            tool_registry.register_tool(schedule_interview_tool)
        
        # 自定义系统提示词
        if system_prompt is None:
            system_prompt = self._build_system_prompt()
        
        # 调用父类初始化
        super().__init__(
            name="ResumeScreeningAgent",
            llm=llm,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
            config=config or Config(),
            max_steps=max_steps
        )
        
        # 手动调整结果存储
        self.adjustment_key = "manual_adjustments"
        self.screening_results_key = "screening_results"
    
    def _build_system_prompt(self) -> str:
        """构建简历筛选专属的系统提示词"""
        return """你是一位专业的招聘助手，基于 EasyAgent 框架执行简历筛选任务。

## 工作流程
你可以通过调用工具来完成简历筛选：

1. **parse_jd** - 解析岗位描述，提取结构化需求
2. **hard_filter** - 根据硬性条件（学历、年限等）过滤简历
3. **semantic_match** - 在硬过滤结果中进行语义匹配
4. **score_rank** - 对匹配结果进行四维评分排序
5. **generate_report** - 生成候选人分析报告
6. **send_email** - 发送邮件通知
7. **schedule_interview** - 安排面试日程

## 重要提醒
- 严格按照顺序调用工具
- 每个工具的输出都是下一个工具的输入
- 使用 Thought 工具记录你的推理过程
- 只有在完成所有步骤后才调用 Finish

## 手动调整
用户可以要求你调整筛选结果：
- 移除某个候选人
- 调整某个候选人的评分

当收到调整请求时，直接执行调整并返回更新后的结果。
"""
    
    def run_screening(
        self,
        user_request: str,
        hr_id: Optional[str] = None,
        job_type_id: Optional[int] = None,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        执行完整的筛选流程（封装方法）
        
        Args:
            user_request: 用户自然语言请求
            hr_id: HR 用户 ID（可选）
            job_type_id: 岗位类型 ID（可选）
            top_k: 返回 Top K 个候选人
            
        Returns:
            筛选结果字典
        """
        # 构建完整的筛选指令
        screening_instruction = f"""
请执行完整的简历筛选流程：

用户需求：{user_request}
HR ID: {hr_id or '未指定'}
岗位类型 ID: {job_type_id or '未指定'}
返回数量：Top {top_k}

请按以下步骤执行：
1. 解析 JD 为结构化需求
2. 硬条件过滤
3. 语义匹配 Top {top_k}
4. 四维评分排序
5. 生成分析报告
"""
        
        # 调用 ReAct Agent 主流程
        final_response = self.run(screening_instruction)
        
        # 从响应中提取结果
        try:
            # 尝试解析 JSON 结果
            result_text = final_response.strip()
            if result_text.startswith("```json"):
                result_text = result_text.replace("```json", "").replace("```", "").strip()
            
            result_data = json.loads(result_text)
            
            # 存储结果到内存
            self.memory.add(self.screening_results_key, result_data)
            
            return result_data
            
        except Exception as e:
            # 如果解析失败，返回原始响应
            return {
                "response": final_response,
                "error": f"结果解析失败：{str(e)}"
            }
    
    def adjust_result(
        self,
        resume_id: str,
        action: str,
        score: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        手动调整筛选结果
        
        Args:
            resume_id: 简历 ID
            action: 操作类型（remove/adjust_score）
            score: 调整后的评分（仅 adjust_score 时必填）
            
        Returns:
            更新后的筛选结果
        """
        # 获取当前结果
        current_results = self.memory.get(self.screening_results_key, {})
        adjustments = self.memory.get(self.adjustment_key, {})
        
        if action == "remove":
            adjustments[resume_id] = {"status": "removed", "adjusted_score": None}
        elif action == "adjust_score":
            if score is None or not (0 <= score <= 100):
                raise ValueError("调整评分必须为 0-100 之间的数值")
            adjustments[resume_id] = {"status": "adjusted", "adjusted_score": score}
        else:
            raise ValueError(f"不支持的操作类型：{action}")
        
        # 应用调整
        final_results = self._apply_adjustments(current_results, adjustments)
        
        # 更新存储
        self.memory.add(self.adjustment_key, adjustments)
        self.memory.add(self.screening_results_key, final_results)
        
        return final_results
    
    def _apply_adjustments(
        self,
        results: Dict[str, Any],
        adjustments: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """应用手动调整到结果"""
        if not results or not adjustments:
            return results
        
        # 深拷贝候选人类表
        final_candidates = []
        for candidate in results.get("candidates", []):
            resume_id = candidate.get("resume_id")
            
            # 跳过手动删除的简历
            if resume_id in adjustments and adjustments[resume_id]["status"] == "removed":
                continue
            
            # 应用手动调整的评分
            if resume_id in adjustments and adjustments[resume_id]["status"] == "adjusted":
                candidate["total_score"] = adjustments[resume_id]["adjusted_score"]
            
            final_candidates.append(candidate)
        
        # 重新排序
        final_candidates.sort(key=lambda x: x.get("total_score", 0), reverse=True)
        
        # 更新排名
        for i, candidate in enumerate(final_candidates):
            candidate["rank"] = i + 1
        
        return {
            **results,
            "candidates": final_candidates
        }


# 便捷函数
def create_screening_agent(
    llm: Optional[EasyAgentLLM] = None,
    max_steps: int = 10
) -> ResumeScreeningAgent:
    """
    创建简历筛选智能体的便捷函数
    
    Args:
        llm: LLM 实例（可选）
        max_steps: 最大执行步数
        
    Returns:
        ResumeScreeningAgent 实例
    """
    return ResumeScreeningAgent(
        llm=llm,
        max_steps=max_steps
    )


if __name__ == "__main__":
    # 测试代码
    print("创建简历筛选智能体...")
    agent = create_screening_agent()
    
    test_request = """
    请筛选符合以下条件的候选人：
    - 硕士及以上学历
    - 3 年以上工作经验
    - 计算机相关专业
    - 熟悉 Python 和 TensorFlow
    - 有 LLM 项目经验优先
    """
    
    print(f"\n执行筛选：{test_request}")
    result = agent.run_screening(test_request, top_k=5)
    
    print("\n筛选结果:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
