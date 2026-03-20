"""
智能简历筛选系统 - 工作记忆实现
基于内存的短期记忆，存储单次筛选任务的中间状态
"""
from typing import Any, Dict, List
import json
from .base import BaseMemory


class WorkingMemory(BaseMemory):
    """
    工作记忆实现类
    用于存储单次筛选任务的上下文信息
    """
    
    def __init__(self):
        self._data: Dict[str, Any] = {}
    
    def add(self, key: str, value: Any) -> None:
        """
        添加记忆项
        :param key: 键名
        :param value: 值（任意类型）
        """
        self._data[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取记忆项
        :param key: 键名
        :param default: 默认值（不存在时返回）
        """
        return self._data.get(key, default)
    
    def delete(self, key: str) -> bool:
        """
        删除记忆项
        :param key: 键名
        :return: 是否删除成功
        """
        if key in self._data:
            del self._data[key]
            return True
        return False
    
    def clear(self) -> None:
        """清空所有记忆"""
        self._data.clear()
    
    def summary(self) -> str:
        """
        生成记忆摘要（用于 ReAct Prompt）
        返回 JSON 格式的任务状态描述
        """
        summary_data = {
            "user_request": self._data.get("user_request", ""),
            "parsed_request": "已解析" if self._data.get("parsed_request") else "未解析",
            "hard_filtered_count": len(self._data.get("hard_filtered_ids", [])),
            "semantic_matched_count": len(self._data.get("semantic_match_results", [])),
            "final_ranked_count": len(self._data.get("final_ranked_results", [])),
            "manual_adjustments": len(self._data.get("manual_adjustments", {}))
        }
        return json.dumps(summary_data, ensure_ascii=False, indent=2)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（序列化用）"""
        return self._data.copy()
    
    def from_dict(self, data: Dict[str, Any]) -> None:
        """从字典加载（反序列化用）"""
        self._data = data.copy()
