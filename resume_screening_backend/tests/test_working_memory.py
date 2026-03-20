"""
测试工作记忆模块
"""
import pytest
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory import WorkingMemory


class TestWorkingMemory:
    """测试工作记忆类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.wm = WorkingMemory()
    
    def teardown_method(self):
        """每个测试后的清理工作"""
        self.wm.clear()
    
    def test_add_and_get(self):
        """测试添加和获取"""
        self.wm.add("user_request", "招聘 AI 算法工程师")
        assert self.wm.get("user_request") == "招聘 AI 算法工程师"
    
    def test_get_with_default(self):
        """测试带默认值的获取"""
        result = self.wm.get("nonexistent", "默认值")
        assert result == "默认值"
    
    def test_delete(self):
        """测试删除"""
        self.wm.add("key1", "value1")
        assert self.wm.delete("key1") is True
        assert self.wm.get("key1") is None
    
    def test_delete_nonexistent(self):
        """测试删除不存在的键"""
        assert self.wm.delete("nonexistent") is False
    
    def test_clear(self):
        """测试清空"""
        self.wm.add("key1", "value1")
        self.wm.add("key2", "value2")
        self.wm.clear()
        
        assert self.wm.get("key1") is None
        assert self.wm.get("key2") is None
    
    def test_summary(self):
        """测试摘要生成"""
        self.wm.add("user_request", "招聘 AI 算法工程师")
        self.wm.add("hard_filtered_ids", ["res_001", "res_002"])
        self.wm.add("semantic_match_results", ["res_001"])
        
        summary = self.wm.summary()
        assert isinstance(summary, str)
        assert "招聘 AI 算法工程师" in summary
        assert "2" in summary  # hard_filtered_count
    
    def test_to_dict(self):
        """测试序列化为字典"""
        self.wm.add("key1", "value1")
        self.wm.add("key2", [1, 2, 3])
        
        result = self.wm.to_dict()
        assert isinstance(result, dict)
        assert result["key1"] == "value1"
        assert result["key2"] == [1, 2, 3]
    
    def test_from_dict(self):
        """测试从字典加载"""
        data = {"key1": "value1", "key2": [1, 2, 3]}
        self.wm.from_dict(data)
        
        assert self.wm.get("key1") == "value1"
        assert self.wm.get("key2") == [1, 2, 3]
    
    def test_multiple_data_types(self):
        """测试多种数据类型"""
        self.wm.add("string", "字符串")
        self.wm.add("int", 42)
        self.wm.add("float", 3.14)
        self.wm.add("list", [1, 2, 3])
        self.wm.add("dict", {"nested": "value"})
        self.wm.add("none", None)
        self.wm.add("bool", True)
        
        assert self.wm.get("string") == "字符串"
        assert self.wm.get("int") == 42
        assert self.wm.get("float") == 3.14
        assert self.wm.get("list") == [1, 2, 3]
        assert self.wm.get("dict") == {"nested": "value"}
        assert self.wm.get("none") is None
        assert self.wm.get("bool") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
