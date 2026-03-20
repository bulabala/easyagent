"""
SMTP 邮件发送工具 - 基于 easy_agents Tool 基类重构
使用 smtplib 实现邮件发送功能
"""
from typing import Dict, List, Optional, Any
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from core.config import settings


class SendEmailTool(Tool):
    """
    SMTP 邮件发送工具
    
    使用 SMTP 协议发送邮件（面试通知、拒信等）
    """
    
    def __init__(self):
        super().__init__(
            name="send_email",
            description="使用 SMTP 协议发送邮件（面试通知、拒信等）",
            expandable=False
        )
        
        self.smtp_server = settings.smtp_server
        self.smtp_port = settings.smtp_port
        self.username = settings.smtp_username
        self.password = settings.smtp_password
        self.from_email = settings.smtp_from_email
        self.use_tls = settings.smtp_use_tls
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="to_email",
                type="string",
                description="收件人邮箱",
                required=True
            ),
            ToolParameter(
                name="subject",
                type="string",
                description="邮件主题",
                required=True
            ),
            ToolParameter(
                name="body",
                type="string",
                description="邮件正文",
                required=True
            ),
            ToolParameter(
                name="html",
                type="boolean",
                description="是否为 HTML 格式",
                required=False,
                default=False
            ),
            ToolParameter(
                name="cc_emails",
                type="array",
                description="抄送邮箱列表",
                required=False,
                default=None
            )
        ]
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行邮件发送
        
        Args:
            parameters: 参数字典，包含 to_email、subject、body、html、cc_emails
            
        Returns:
            ToolResponse: 发送结果
        """
        to_email = parameters.get("to_email", "")
        subject = parameters.get("subject", "")
        body = parameters.get("body", "")
        html = parameters.get("html", False)
        cc_emails = parameters.get("cc_emails", None)
        
        # 参数校验
        if not to_email:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="收件人邮箱不能为空"
            )
        
        if not subject or len(subject.strip()) == 0:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="邮件主题不能为空"
            )
        
        if not body or len(body.strip()) == 0:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="邮件正文不能为空"
            )
        
        # 验证配置
        if not self.username or not self.password or not self.from_email:
            return ToolResponse.error(
                code=ToolErrorCode.CONFIGURATION_ERROR,
                message="SMTP 配置不完整，请检查.env 文件中的邮件配置"
            )
        
        try:
            # 创建邮件
            msg = MIMEMultipart('alternative')
            msg['Subject'] = Header(subject, 'utf-8')
            msg['From'] = self.from_email
            msg['To'] = to_email
            
            if cc_emails:
                msg['Cc'] = ', '.join(cc_emails)
            
            content_type = 'html' if html else 'plain'
            msg.attach(MIMEText(body, content_type, 'utf-8'))
            
            recipients = [to_email]
            if cc_emails:
                recipients.extend(cc_emails)
            
            # 连接 SMTP 服务器并发送邮件
            if self.use_tls:
                server = smtplib.SMTP(self.smtp_server, self.smtp_port)
                server.starttls()
            else:
                server = smtplib.SMTP_SSL(self.smtp_server, self.smtp_port)
            
            server.login(self.username, self.password)
            server.sendmail(self.from_email, recipients, msg.as_string())
            server.quit()
            
            return ToolResponse.success(
                text=f"邮件已成功发送至 {to_email}",
                data={
                    "success": True,
                    "to": to_email,
                    "subject": subject,
                    "recipients_count": len(recipients)
                },
                context={
                    "smtp_server": self.smtp_server,
                    "use_tls": self.use_tls
                }
            )
            
        except smtplib.SMTPAuthenticationError as e:
            return ToolResponse.error(
                code=ToolErrorCode.AUTHENTICATION_ERROR,
                message=f"SMTP 认证失败：{str(e)}"
            )
        except smtplib.SMTPConnectError as e:
            return ToolResponse.error(
                code=ToolErrorCode.CONNECTION_ERROR,
                message=f"无法连接 SMTP 服务器：{str(e)}"
            )
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"邮件发送失败：{str(e)}"
            )
    
    @tool_action("batch_send", "批量发送邮件")
    def send_batch(
        self,
        emails: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        批量发送邮件
        
        Args:
            emails: 邮件列表，每个包含 to_email, subject, body, html
            
        Returns:
            每封邮件的发送结果
        """
        results = []
        
        for email_data in emails:
            try:
                result = self.run({
                    "to_email": email_data.get("to_email"),
                    "subject": email_data.get("subject"),
                    "body": email_data.get("body"),
                    "html": email_data.get("html", False),
                    "cc_emails": email_data.get("cc_emails")
                })
                results.append(result.to_dict())
            except Exception as e:
                results.append({
                    "success": False,
                    "error": str(e),
                    "to": email_data.get("to_email")
                })
        
        return results
    
    @tool_action("test_connection", "测试 SMTP 连接")
    def test_connection(self) -> bool:
        """
        测试 SMTP 连接
        
        Returns:
            是否连接成功
        """
        try:
            if self.use_tls:
                server = smtplib.SMTP(self.smtp_server, self.smtp_port)
                server.starttls()
            else:
                server = smtplib.SMTP_SSL(self.smtp_server, self.smtp_port)
            
            server.login(self.username, self.password)
            server.quit()
            
            return True
            
        except Exception:
            return False


# 全局工具实例
send_email_tool = SendEmailTool()


if __name__ == "__main__":
    # 测试代码（需要配置 SMTP）
    print("SMTP 邮件发送工具")
    print(f"SMTP 服务器：{send_email_tool.smtp_server}")
    print(f"端口：{send_email_tool.smtp_port}")
    print(f"TLS: {send_email_tool.use_tls}")
    
    # 测试连接
    connected = send_email_tool.test_connection()
    print(f"连接状态：{'✅ 成功' if connected else '❌ 失败'}")
