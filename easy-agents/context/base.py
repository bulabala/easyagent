from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from datetime import datetime


class PacketType(Enum):
    """候选信息包的类型枚举"""
    FULL_CONTENT = "full_content"   # 包含完整内容
    REFERENCE = "reference"          # 仅包含元数据引用


@dataclass
class ContextPacket:
    """候选信息包
    
    候选信息包是系统中信息的基本单元。每个候选信息都会被封装为一个 ContextPacket，
    包含内容、时间戳、token 数量和相关性分数等核心属性。这种统一的数据结构简化了
    后续的选择和排序逻辑。
    
    Attributes:
        content: 信息内容。对于 REFERENCE 类型，可以是描述文本（如文件路径）。
        timestamp: 信息的时间戳。
        token_count: 信息的 token 数量。
        packet_type: 信息包的类型（完整内容或引用）。
        relevance_score: 信息的相关性分数（0.0-1.0）。
        metadata: 附加的元数据字典。
        retrieval_tool: 获取完整内容的工具名称（仅 REFERENCE 类型使用）。
        retrieval_params: 获取完整内容的工具参数（仅 REFERENCE 类型使用）。
    """
    content: str                     # 对于REFERENCE，可以是描述文本（如文件路径）
    timestamp: datetime
    token_count: int
    packet_type: PacketType = PacketType.FULL_CONTENT
    relevance_score: float = 0.5
    metadata: Optional[Dict[str, Any]] = field(default_factory=dict)
    
    # 引用专用字段：如何获取完整内容
    retrieval_tool: Optional[str] = None      # 如 "terminal", "memory", "rag"
    retrieval_params: Optional[Dict] = None   # 如 {"command": "cat /path"}


@dataclass
class ContextConfig:
    """上下文构建配置

    Attributes:
        max_tokens: 最大 token 数量
        reserve_ratio: 为系统指令预留的比例(0.0-1.0)
        min_relevance: 最低相关性阈值
        enable_compression: 是否启用压缩
        recency_weight: 新近性权重(0.0-1.0)
        relevance_weight: 相关性权重(0.0-1.0)
        enable_jit: 是否启用 JIT 模式
        jit_providers: 哪些 Provider 使用引用模式
    """
    max_tokens: int = 3000
    reserve_ratio: float = 0.2
    min_relevance: float = 0.1
    enable_compression: bool = True
    recency_weight: float = 0.3
    relevance_weight: float = 0.7
    enable_jit: bool = False           # 是否启用JIT模式
    jit_providers: list = None         # 哪些Provider使用引用模式

    def __post_init__(self):
        """验证配置参数"""
        assert 0.0 <= self.reserve_ratio <= 1.0, "reserve_ratio 必须在 [0, 1] 范围内"
        assert 0.0 <= self.min_relevance <= 1.0, "min_relevance 必须在 [0, 1] 范围内"
        assert abs(self.recency_weight + self.relevance_weight - 1.0) < 1e-6, \
            "recency_weight + relevance_weight 必须等于 1.0"
        if self.jit_providers is None:
            self.jit_providers = []
