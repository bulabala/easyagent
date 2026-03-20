"""
文档类定义
表示单个文档的基本结构
"""

from typing import Dict, Any


class Document:
    """
    文档类，表示单个文档的基本结构
    """
    def __init__(self, id: str, content: str, metadata: Dict[str, Any] = None):
        self.id = id
        self.content = content
        self.metadata = metadata or {}