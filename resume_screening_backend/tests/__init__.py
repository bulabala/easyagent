"""
智能简历筛选系统 - 测试初始化
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def test_config():
    """测试配置"""
    return {
        "sqlite_db_path": "./data/sqlite/test_screening.db",
        "chroma_db_path": "./data/chroma_db_test"
    }
