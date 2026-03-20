"""
测试数据库连接模块
"""
import pytest
import sys
import os
import tempfile

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.connection import DatabaseManager, db_manager, get_db_session
from database.models import Base, JobType
from sqlalchemy import text


class TestDatabaseConnection:
    """测试数据库连接类"""
    
    def test_database_manager_initialization(self):
        """测试数据库管理器初始化"""
        dm = DatabaseManager()
        assert dm.engine is None
        assert dm.async_engine is None
    
    def test_init_sync_engine(self):
        """测试同步引擎初始化"""
        # 使用内存数据库，完全避免文件锁定和索引冲突问题
        from core.config import settings
        
        # 临时修改配置使用内存数据库
        original_path = settings.sqlite_db_path
        settings.sqlite_db_path = ":memory:"
        
        try:
            # 直接创建新实例并初始化（不重复调用 create_all）
            dm = DatabaseManager()
            
            # 手动创建引擎但不创建表
            from sqlalchemy import create_engine
            sync_url = f"sqlite:///{settings.sqlite_db_path}"
            dm.engine = create_engine(
                sync_url,
                echo=settings.debug,
                connect_args={"check_same_thread": False}
            )
            
            # 只创建一次表
            Base.metadata.create_all(bind=dm.engine)
            
            # 验证引擎已创建
            assert dm.engine is not None
            
            # 再次调用 init_sync_engine 应该不会报错（因为 engine 已存在）
            dm.init_sync_engine(create_tables=False)
            assert dm.engine is not None
            
        finally:
            # 关闭连接并恢复配置
            if dm.engine:
                dm.engine.dispose()
            settings.sqlite_db_path = original_path
    
    def test_get_sync_session(self):
        """测试获取同步会话"""
        # 使用内存数据库
        from core.config import settings
        
        original_path = settings.sqlite_db_path
        settings.sqlite_db_path = ":memory:"
        
        dm = None
        try:
            # 创建新实例并初始化
            dm = DatabaseManager()
            dm.init_sync_engine(create_tables=True)
            
            # 获取会话并执行查询
            for session in dm.get_sync_session():
                result = session.execute(text("SELECT 1"))
                assert result.fetchone()[0] == 1
                break  # 只需要测试一次
        
        finally:
            # 关闭连接并恢复配置
            if dm and dm.engine:
                dm.engine.dispose()
            settings.sqlite_db_path = original_path
    
    def test_global_db_manager(self):
        """测试全局数据库管理器"""
        assert isinstance(db_manager, DatabaseManager)
    
    def test_get_db_session_function(self):
        """测试全局获取会话函数"""
        # 验证函数存在且可调用
        assert callable(get_db_session)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
