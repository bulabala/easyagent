import os
import subprocess
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from .base import Tool, tool_action


try:
    from .tool_executor import ToolExecutor
except ImportError:
    from tool_executor import ToolExecutor

logger = logging.getLogger(__name__)


@dataclass
class TerminalConfig:
    """TerminalTool 配置"""
    workspace: str = "./"  # 工作目录
    timeout: int = 30      # 超时时间（秒）
    max_output_size: int = 10 * 1024 * 1024  # 最大输出大小（10MB）
    allow_cd: bool = True  # 是否允许 cd 命令


class TerminalTool(Tool):
    """
    安全的终端工具，提供文件系统访问功能
    包含四层安全机制：命令白名单、工作目录限制、超时控制、输出大小限制
    """
    
    # 第一层：命令白名单
    ALLOWED_COMMANDS = {
        # 文件列表与信息
        'ls', 'dir', 'tree',
        # 文件内容查看
        'cat', 'head', 'tail', 'less', 'more',
        # 文件搜索
        'find', 'grep', 'egrep', 'fgrep',
        # 文本处理
        'wc', 'sort', 'uniq', 'cut', 'awk', 'sed',
        # 目录操作
        'pwd', 'cd',
        # 文件信息
        'file', 'stat', 'du', 'df',
        # 其他
        'echo', 'which', 'whereis',
    }
    
    def __init__(self, config: Optional[TerminalConfig] = None):
        """
        初始化 TerminalTool
        
        Args:
            config: 终端配置
        """
        super().__init__(
            name="terminal_tool", 
            description="安全的终端工具，支持文件系统访问和命令执行", 
            expandable=False
        )
        self.config = config or TerminalConfig()
        
        # 初始化工作目录
        self.workspace = Path(self.config.workspace).resolve()
        if not self.workspace.exists():
            self.workspace.mkdir(parents=True, exist_ok=True)
        
        # 当前工作目录
        self.current_dir = self.workspace
        
        logger.info(f"TerminalTool 初始化完成，工作目录: {self.workspace}")
    
    def run(self, params: Dict[str, Any]) -> str:
        """
        执行终端命令
        
        Args:
            params: 命令参数，格式为 {"command": "命令"}
            
        Returns:
            命令执行结果
        """
        if "command" not in params:
            return "❌ 错误：缺少 'command' 参数"
        
        command = params["command"].strip()
        if not command:
            return "❌ 错误：命令不能为空"
        
        # 解析命令
        parts = command.split()
        if not parts:
            return "❌ 错误：无效命令"
        
        cmd_name = parts[0].lower()
        
        # 第一层：命令白名单检查
        if cmd_name not in self.ALLOWED_COMMANDS:
            return f"❌ 不允许执行命令: {cmd_name}（命令不在白名单中）"
        
        # 第二层：工作目录限制检查
        if cmd_name == "cd":
            return self._handle_cd(parts)
        
        # 第三层：超时控制和第四层：输出大小限制
        return self._execute_command(command)
    
    def _handle_cd(self, parts: List[str]) -> str:
        """处理 cd 命令"""
        if not self.config.allow_cd:
            return "❌ cd 命令已禁用"
        
        if len(parts) < 2:
            # cd 无参数，返回当前目录
            return f"当前目录: {self.current_dir}"
        
        target_dir = parts[1]
        
        # 处理相对路径
        if target_dir == "..":
            new_dir = self.current_dir.parent
        elif target_dir == ".":
            new_dir = self.current_dir
        elif target_dir == "~":
            new_dir = self.workspace
        else:
            new_dir = (self.current_dir / target_dir).resolve()
        
        # 第二层：工作目录限制检查
        try:
            new_dir.relative_to(self.workspace)
        except ValueError:
            return f"❌ 不允许访问工作目录外的路径: {new_dir}"
        
        # 检查目录是否存在
        if not new_dir.exists():
            return f"❌ 目录不存在: {new_dir}"
        
        if not new_dir.is_dir():
            return f"❌ 不是目录: {new_dir}"
        
        # 更新当前目录
        self.current_dir = new_dir
        return f"✅ 切换到目录: {self.current_dir}"
    
    def _execute_command(self, command: str) -> str:
        """执行命令"""
        try:
            # 在当前目录下执行命令
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.current_dir),  # 在当前工作目录执行
                capture_output=True,
                text=True,
                timeout=self.config.timeout,
                env=os.environ.copy()
            )
            
            # 合并标准输出和标准错误
            output = result.stdout
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"
            
            # 第四层：输出大小限制检查
            if len(output) > self.config.max_output_size:
                output = output[:self.config.max_output_size]
                output += f"\n\n⚠️ 输出被截断（超过 {self.config.max_output_size} 字节）"
            
            # 添加返回码信息
            if result.returncode != 0:
                output = f"⚠️ 命令返回码: {result.returncode}\n\n{output}"
            
            return output if output else "✅ 命令执行成功（无输出）"
            
        except subprocess.TimeoutExpired:
            return f"❌ 命令执行超时（超过 {self.config.timeout} 秒）"
        except Exception as e:
            return f"❌ 命令执行失败: {e}"
    
    def get_current_dir(self) -> str:
        """获取当前目录"""
        return str(self.current_dir)
    
    def get_workspace(self) -> str:
        """获取工作目录"""
        return str(self.workspace)


def init_terminal_tool(config: Optional[TerminalConfig] = None):
    """
    初始化 TerminalTool 
    
    Args:
        config: 终端配置
        
    Returns:
        配置好的TerminalTool实例
    """
    return TerminalTool(config=config)