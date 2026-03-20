from typing import Dict, Any, List
from ..skills import SkillLoader
from .base import Tool, tool_action, ToolParameter
from pathlib import Path
import json


class SkillTool(Tool):
    """
    Skill Tool - 技能工具

    允许 Agent 按需加载领域知识。

    特性：
    - 渐进式披露：仅在需要时加载完整技能
    - 缓存友好：作为 tool_result 注入，不修改 system_prompt
    - 资源提示：自动列出可用的脚本、文档、示例等
    - 参数替换：支持 $ARGUMENTS 占位符

    使用示例：
        >>> from hello_agents.skills import SkillLoader
        >>> from hello_agents.tools.builtin.skill_tool import SkillTool
        >>> loader = SkillLoader(skills_dir=Path("skills"))
        >>> tool = SkillTool(skill_loader=loader)
        >>> # Agent 调用
        >>> response = tool.run({"skill": "pdf"})
    """

    def __init__(self, skill_loader: SkillLoader = None):
        """
        初始化技能工具
        
        Args:
            skill_loader: 技能加载器实例
        """
        self.skill_loader = skill_loader or SkillLoader(skills_dir=Path("skills"))
        # 生成动态描述
        descriptions = self.skill_loader.get_descriptions()
        
        super().__init__(
            name="skill_tool", 
            description=f"""技能工具，允许Agent按需加载领域知识。

可用技能：
{descriptions}

何时使用：
- 任务明确匹配某个技能描述时，立即使用
- 开始领域特定工作之前
- 需要模型不具备的专业知识时

注意：加载技能后，请严格遵循技能说明来完成用户任务。""", 
            expandable=True
        )

    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行技能工具的默认操作
        
        Args:
            parameters: 参数字典，应包含skill键指定要加载的技能
            
        Returns:
            操作结果
        """
        skill_name = parameters.get("skill")
        if not skill_name:
            return "错误：必须指定skill参数"
        
        # 获取可选的args参数，用于替换$ARGUMENTS占位符
        args = parameters.get("args", "")
        
        return self._load_skill(skill_name, args)

    def get_parameters(self) -> List[ToolParameter]:
        """
        获取工具参数定义
        """
        return [
            ToolParameter(
                name="skill",
                type="string",
                description="要加载的技能名称",
                required=True
            ),
            ToolParameter(
                name="args",
                type="string",
                description="可选参数，将替换 SKILL.md 中的 $ARGUMENTS 占位符",
                required=False,
                default=""
            )
        ]

    @tool_action("skill_load", "按需加载技能")
    def _load_skill(self, skill_name: str, args: str = "") -> str:
        """
        加载指定技能
        
        Args:
            skill_name: 技能名称
            args: 可选参数，用于替换$ARGUMENTS占位符
            
        Returns:
            技能内容
        """
        try:
            skill = self.skill_loader.get_skill(skill_name)
            if not skill:
                available = ", ".join(self.skill_loader.list_skills())
                return f"错误：技能 '{skill_name}' 不存在。可用技能：{available}"

            # 替换 $ARGUMENTS 占位符
            content = skill.body
            if "$ARGUMENTS" in content:
                content = content.replace("$ARGUMENTS", args)

            # 构建返回信息，包含技能主体内容和资源信息
            result = {
                "name": skill.name,
                "description": skill.description,
                "body": content,
                "resources": {
                    "scripts": [str(script) for script in skill.scripts],
                    "examples": [str(example) for example in skill.examples],
                    "references": [str(reference) for reference in skill.references]
                }
            }
            
            # 生成资源提示
            resources_hint = self._get_resources_hint(skill)
            
            # 构造完整技能内容（缓存友好的注入方式）
            full_content = f"""<skill-loaded name="{skill.name}">
{content}
{resources_hint}
</skill-loaded>

✅ 技能已加载：{skill.name}
📝 描述：{skill.description}

请严格遵循上述技能说明来完成用户任务。"""
            
            return full_content
        except Exception as e:
            return f"加载技能时发生错误: {str(e)}"

    @tool_action("skill_list", "列出所有可用技能")
    def _list_skills(self) -> str:
        """
        列出所有可用技能
        
        Returns:
            技能列表
        """
        try:
            skills = self.skill_loader.list_skills()
            if not skills:
                return "当前没有可用的技能"
            
            result = "## 可用技能列表\n"
            for skill_name in skills:
                skill = self.skill_loader.get_skill(skill_name)
                if skill:
                    result += f"- **{skill_name}**: {skill.description}\n"
            
            return result
        except Exception as e:
            return f"获取技能列表时发生错误: {str(e)}"

    @tool_action("skill_info", "获取技能描述信息")
    def _get_skill_descriptions(self) -> str:
        """
        获取所有技能的描述信息
        
        Returns:
            技能描述信息
        """
        try:
            return self.skill_loader.get_descriptions()
        except Exception as e:
            return f"获取技能描述时发生错误: {str(e)}"
    
    def _get_resources_hint(self, skill) -> str:
        """生成资源提示文本

        Args:
            skill: Skill 对象

        Returns:
            格式化的资源提示文本
        """
        resources = []

        for folder, label in [
            ("scripts", "脚本"),
            ("references", "参考文档"),
            ("assets", "资源"),
            ("examples", "示例")
        ]:
            folder_path = skill.dir / folder
            if folder_path.exists():
                files = list(folder_path.glob("*"))
                if files:
                    file_list = ", ".join(f.name for f in files[:5])  # 最多显示 5 个
                    if len(files) > 5:
                        file_list += f" 等 {len(files)} 个文件"
                    resources.append(f"  - {label}：{file_list}")

        if not resources:
            return ""

        return "\n\n**可用资源**：\n" + "\n".join(resources)


def init_skill_tool(skill_loader: SkillLoader = None):
    """
    初始化技能工具
    
    Args:
        skill_loader: 技能加载器实例
        
    Returns:
        技能工具实例
    """
    return SkillTool(skill_loader=skill_loader)