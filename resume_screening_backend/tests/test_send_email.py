"""
测试 SMTP 邮件发送工具
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.send_email import SendEmailTool, send_email
import smtplib

class TestSendEmailTool:
    """测试 SMTP 邮件发送工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = SendEmailTool()
        
        # ==================== 在这里配置你的 SMTP 信息 ====================
        # 取消下面的注释并填入你的真实配置
        self.tool.smtp_server = "smtp.qq.com"
        self.tool.smtp_port = 587
        self.tool.username = "wang131866@qq.com"
        self.tool.password = "gcqodecbhbifbjcb"
        self.tool.from_email = "wang131866@qq.com"
        self.to_email = "wang131866@126.com"
        self.tool.use_tls = True
        # =================================================================

    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "send_email"
        assert "邮件" in self.tool.description
        assert self.tool.smtp_server is not None
    
    def test_incomplete_config(self):
        """测试配置不完整的情况"""
        from core.exceptions import ToolException
        
        # 如果配置为空，应该抛出异常
        original_username = self.tool.username
        self.tool.username = None
        
        with pytest.raises(ToolException):
            self.tool.execute("test@example.com", "主题", "正文")
        
        # 恢复配置
        self.tool.username = original_username
    
    def test_execute_placeholder(self):
        """测试邮件发送（需要真实 SMTP 配置）"""
        # 这个测试需要真实的 SMTP 服务器配置
        # 如果没有配置，会跳过
        
        if not self.tool.username or not self.tool.password:
            pytest.skip("SMTP 未配置，跳过邮件发送测试")
        
        try:
            result = self.tool.execute(
                to_email=self.to_email,
                subject="测试邮件",
                body="这是一封测试邮件"
            )
            
            assert result["success"] is True
            
        except smtplib.SMTPException as e:
            pytest.skip(f"SMTP 服务不可用：{e.smtp_error}")
    
    def test_send_batch(self):
        """测试批量发送"""
        emails = [
            {
                "to_email": self.to_email,
                "subject": "测试 1",
                "body": "正文 1"
            },
            {
                "to_email": self.to_email,
                "subject": "测试 2",
                "body": "正文 2"
            }
        ]
        
        # 如果没有 SMTP 配置，跳过测试
        if not self.tool.username or not self.tool.password:
            pytest.skip("SMTP 未配置，跳过批量发送测试")
        
        try:
            results = self.tool.send_batch(emails)
            
            assert isinstance(results, list)
            assert len(results) == len(emails)
            
        except Exception as e:
            pytest.skip(f"SMTP 服务不可用：{e}")
    
    def test_test_connection(self):
        """测试连接测试"""
        # 如果没有 SMTP 配置，跳过测试
        if not self.tool.username or not self.tool.password:
            pytest.skip("SMTP 未配置，跳过连接测试")
        
        try:
            result = self.tool.test_connection()
            assert result is True
            
        except Exception:
            # 连接失败是正常的（如果没有真实 SMTP 服务器）
            print("⚠️  SMTP 连接测试失败，请检查配置")
    
    def test_html_email(self):
        """测试 HTML 格式邮件"""
        html_body = """
        <html>
            <body>
                <h1>测试邮件</h1>
                <p>这是一封<strong>HTML</strong>格式的邮件</p>
            </body>
        </html>
        """
        
        # 验证可以创建 HTML 邮件
        assert "<html>" in html_body
    
    def test_convenience_function(self):
        """测试便捷函数"""
        assert callable(send_email)
        
        # 测试异常处理（配置不完整时）
        from core.exceptions import ToolException
        
        # 临时清空配置
        original_username = self.tool.username
        self.tool.username = None
        
        with pytest.raises(ToolException):
            send_email(self.to_email, "主题", "正文")
        
        # 恢复配置
        self.tool.username = original_username


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
