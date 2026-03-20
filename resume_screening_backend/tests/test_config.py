"""
测试核心配置模块
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import Settings, settings, get_settings


class TestSettings:
    """测试配置类"""
    
    def test_settings_initialization(self):
        """测试配置初始化"""
        assert settings.project_name == "智能简历筛选系统"
        assert settings.debug is True
        assert settings.llm_temperature >= 0.0 and settings.llm_temperature <= 1.0
    
    def test_dimension_weights(self):
        """测试评分权重默认值"""
        weights = settings.dimension_weights
        
        # 验证权重和为 1
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.0001, f"权重和应为 1，实际为{total}"
        
        # 验证各权重在合理范围
        assert 0.0 <= weights["semantic_match"] <= 1.0
        assert 0.0 <= weights["memory_match"] <= 1.0
        assert 0.0 <= weights["resume_quality"] <= 1.0
        assert 0.0 <= weights["user_priority"] <= 1.0
    
    def test_fusion_weights_validation(self):
        """测试融合权重验证"""
        # 验证 fusion_hr_weight + fusion_market_weight = 1.0
        total_fusion = settings.fusion_hr_weight + settings.fusion_market_weight
        assert abs(total_fusion - 1.0) < 0.001, "融合权重和必须为 1.0"
    
    def test_get_settings_function(self):
        """测试获取配置函数"""
        config = get_settings()
        assert isinstance(config, Settings)
        assert config == settings
    
    def test_ensure_directories(self):
        """测试目录创建"""
        # 调用 ensure_directories 不应抛出异常
        settings.ensure_directories()
        
        # 验证目录存在
        import os
        assert os.path.exists(os.path.dirname(settings.sqlite_db_path))
        assert os.path.exists(settings.chroma_db_path)
        assert os.path.exists(settings.resume_storage_path)
        assert os.path.exists(settings.cache_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
