"""
智能简历筛选系统 - 数据库连接管理
基于 SQLAlchemy 异步引擎
"""
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from typing import AsyncGenerator, Generator
from contextlib import contextmanager
import os

from .models import Base
from core.config import settings


class DatabaseManager:
    """数据库管理器"""
    
    def __init__(self):
        self.engine = None
        self.async_engine = None
        self.SessionLocal = None
        self.AsyncSessionLocal = None
    
    def init_sync_engine(self, create_tables: bool = True):
        """初始化同步数据库引擎（用于脚本和初始化）
        
        Args:
            create_tables: 是否创建表，默认为 True
        """
        # 如果引擎已存在，直接返回
        if self.engine is not None:
            return
            
        # 确保目录存在（内存数据库不需要）
        if settings.sqlite_db_path != ":memory:":
            db_dir = os.path.dirname(settings.sqlite_db_path)
            os.makedirs(db_dir, exist_ok=True)
        
        # SQLite 同步连接字符串
        sync_url = f"sqlite:///{settings.sqlite_db_path}"
        self.engine = create_engine(
            sync_url,
            echo=settings.debug,
            connect_args={"check_same_thread": False}
        )
        
        # 创建表
        if create_tables:
            Base.metadata.create_all(bind=self.engine)
        
        # 创建同步 session factory
        self.SessionLocal = sessionmaker(bind=self.engine, class_=Session)
    
    def init_async_engine(self):
        """初始化异步数据库引擎（用于 FastAPI）"""
        db_dir = os.path.dirname(settings.sqlite_db_path)
        os.makedirs(db_dir, exist_ok=True)
        
        # SQLite 异步连接字符串
        async_url = f"sqlite+aiosqlite:///{settings.sqlite_db_path}"
        self.async_engine = create_async_engine(
            async_url,
            echo=settings.debug,
            connect_args={"check_same_thread": False}
        )
        
        # 异步 session factory
        self.AsyncSessionLocal = async_sessionmaker(
            self.async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False
        )
    
    async def get_async_session(self) -> AsyncGenerator[AsyncSession, None]:
        """获取异步数据库会话（依赖注入用）"""
        if not self.AsyncSessionLocal:
            self.init_async_engine()
        
        async with self.AsyncSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()
    
    def get_sync_session(self) -> Generator[Session, None, None]:
        """获取同步数据库会话"""
        if not self.SessionLocal:
            self.init_sync_engine()
        
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


# 全局数据库管理器实例
db_manager = DatabaseManager()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """获取同步数据库会话（上下文管理器方式）"""
    if not db_manager.SessionLocal:
        db_manager.init_sync_engine()
    
    session = db_manager.SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


async def get_async_db_session():
    """获取异步数据库会话（依赖注入用）"""
    async for session in db_manager.get_async_session():
        yield session
