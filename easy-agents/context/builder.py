import tiktoken

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging
import math

from .base import ContextPacket, ContextConfig, PacketType
from .info_provider import InfoProvider, HistoryProvider, MemoryProvider, FileSystemProvider, RagProvider
from .token_counter import TokenCounter
from core.message import Message

logger = logging.getLogger(__name__)


@dataclass
class SelectionResult:
    """选择结果"""
    selected_packets: List[ContextPacket]
    total_tokens: int
    dropped_count: int


class ContextBuilder:
    """上下文构建器
    
    实现 Gather-Select-Structure-Compress 上下文构建流程：
    1. Gather: 从多源收集候选信息（历史、工具结果）
    2. Select: 基于优先级、相关性、多样性筛选
    3. Structure: 组织成结构化上下文模板
    4. Compress: 在预算内压缩与规范化
    """

    def __init__(
        self, 
        config: ContextConfig, 
        providers: List[InfoProvider],
        token_counter: Optional[TokenCounter] = None
    ):
        """
        Args:
            config: 上下文构建配置
            providers: 信息提供者列表
            token_counter: Token计数器，如果为None则使用默认实现
        """
        self.config = config
        self.providers = providers
        self.token_counter = token_counter or TokenCounter()
        
        # 默认格式化模板
        self.template = """[上下文构建时间] {timestamp}

[用户查询] {user_query}

[相关上下文]
{context_sections}

[当前对话]"""

    def build(
        self, 
        user_query: str, 
        conversation_history: Optional[List[Message]] = None,
        system_instructions: Optional[str] = None,
        additional_packets: Optional[List[ContextPacket]] = None,
        **kwargs
    ) -> str:
        """构建上下文
        
        Args:
            user_query: 用户查询
            conversation_history: 对话历史（可选）
            system_instructions: 系统指令（可选）
            additional_packets: 额外的候选信息包（可选）
            **kwargs: 传递给各个Provider的额外参数
            
        Returns:
            构建好的上下文字符串
        """
        logger.info(f"开始构建上下文，用户查询: {user_query[:100]}...")
        
        # 1. Gather阶段：收集候选信息
        packets = self._gather(
            user_query, 
            conversation_history, 
            system_instructions, 
            additional_packets,
            **kwargs
        )
        logger.info(f"Gather阶段完成，收集到 {len(packets)} 个候选信息包")
        
        # 2. 计算可用Token
        system_tokens = self.token_counter.count_tokens(system_instructions or "")
        available_tokens = int(self.config.max_tokens * (1 - self.config.reserve_ratio)) - system_tokens
        logger.info(f"系统指令Token: {system_tokens}, 可用Token: {available_tokens}")
        
        if available_tokens <= 0:
            logger.warning("可用Token不足，返回空上下文")
            return ""
        
        # 3. Select阶段：筛选信息
        selection_result = self._select(packets, user_query)
        logger.info(f"Select阶段完成，选中 {len(selection_result.selected_packets)} 个信息包，总Token: {selection_result.total_tokens}")
        
        # 4. Structure阶段：结构化
        structured_context = self._structure(
            selection_result.selected_packets, 
            user_query, 
            system_instructions
        )
        logger.info(f"Structure阶段完成，结构化上下文Token: {self.token_counter.count_tokens(structured_context)}")
        
        # 5. Compress阶段：压缩（如果需要）
        if self.config.enable_compression:
            final_context = self._compress(structured_context)
            logger.info(f"Compress阶段完成，最终上下文Token: {self.token_counter.count_tokens(final_context)}")
        else:
            final_context = structured_context
            
        return final_context

    def _gather(
        self,
        user_query: str,
        conversation_history: Optional[List[Message]] = None,
        system_instructions: Optional[str] = None,
        additional_packets: Optional[List[ContextPacket]] = None,
        **kwargs
    ) -> List[ContextPacket]:
        """Gather阶段：收集候选信息
        
        Args:
            user_query: 用户查询
            conversation_history: 对话历史（可选）
            system_instructions: 系统指令（可选）
            additional_packets: 额外的候选信息包（可选）
            **kwargs: 传递给各个Provider的额外参数
            
        Returns:
            收集到的候选信息包列表
        """
        packets = []
        
        # P0: 系统指令（强约束）
        if system_instructions:
            packets.append(ContextPacket(
                content=system_instructions,
                timestamp=datetime.now(),
                token_count=self.token_counter.count_tokens(system_instructions),
                packet_type=PacketType.FULL_CONTENT,
                relevance_score=1.0,  # 系统指令相关性最高
                metadata={"type": "instructions"},
                retrieval_tool=None,
                retrieval_params=None
            ))

        # 从各个Provider收集信息
        for provider in self.providers:
            try:
                provider_packets = provider.get_info(user_query, **kwargs)
                if provider_packets:
                    # 如果启用了JIT且该Provider在JIT列表中，可能需要转换为引用模式
                    if (self.config.enable_jit and 
                        provider.name in self.config.jit_providers and
                        not all(p.packet_type == PacketType.REFERENCE for p in provider_packets)):
                        # 这里可以根据Provider类型决定是否转换为引用
                        # 为了简化，我们假设Provider自己决定返回类型
                        pass
                    packets.extend(provider_packets)
            except Exception as e:
                logger.error(f"Provider {provider.name} 收集信息失败: {e}")
        
        # P3: 对话历史（辅助材料）
        if conversation_history:
            # 只保留最近N条
            recent_history = conversation_history[-10:]
            history_text = "\n".join([
                f"[{msg.role}] {msg.content}"
                for msg in recent_history
            ])
            packets.append(ContextPacket(
                content=history_text,
                timestamp=datetime.now(),
                token_count=self.token_counter.count_tokens(history_text),
                packet_type=PacketType.FULL_CONTENT,
                relevance_score=0.5,  # 历史相关性中等
                metadata={"type": "history", "count": len(recent_history)},
                retrieval_tool=None,
                retrieval_params=None
            ))

        # 添加额外包（如工具调用结果）
        if additional_packets:
            packets.extend(additional_packets)
            
        return packets

    def _select(
        self,
        packets: List[ContextPacket],
        user_query: str
    ) -> SelectionResult:
        """Select阶段：基于分数与预算的筛选
        
        Args:
            packets: 候选信息包列表
            user_query: 用户查询
            
        Returns:
            选择结果
        """
        if not packets:
            return SelectionResult([], 0, 0)
            
        # 1) 计算相关性（关键词重叠）
        query_tokens = set(user_query.lower().split())
        for packet in packets:
            content_tokens = set(packet.content.lower().split())
            if len(query_tokens) > 0:
                overlap = len(query_tokens & content_tokens)
                packet.relevance_score = overlap / len(query_tokens)
            else:
                packet.relevance_score = 0.0
        
        # 2) 计算新近性（指数衰减）
        def recency_score(ts: datetime) -> float:
            delta = max((datetime.now() - ts).total_seconds(), 0)
            tau = 3600  # 1小时时间尺度，可暴露到配置
            return math.exp(-delta / tau)
        
        # 3) 计算复合分：0.7*相关性 + 0.3*新近性
        scored_packets: List[Tuple[float, ContextPacket]] = []
        for p in packets:
            rec = recency_score(p.timestamp)
            score = 0.7 * p.relevance_score + 0.3 * rec
            scored_packets.append((score, p))
        
        # 4) 系统指令单独拿出，固定纳入
        system_packets = [p for (_, p) in scored_packets if p.metadata.get("type") == "instructions"]
        remaining = [p for (s, p) in sorted(scored_packets, key=lambda x: x[0], reverse=True)
                     if p.metadata.get("type") != "instructions"]
        
        # 5) 依据 min_relevance 过滤（对非系统包）
        filtered = [p for p in remaining if p.relevance_score >= self.config.min_relevance]
        
        # 6) 按预算填充
        available_tokens = int(self.config.max_tokens * (1 - self.config.reserve_ratio))
        selected: List[ContextPacket] = []
        used_tokens = 0
        
        # 先放入系统指令（不排序）
        for p in system_packets:
            if used_tokens + p.token_count <= available_tokens:
                selected.append(p)
                used_tokens += p.token_count
        
        # 再按分数加入其余
        for p in filtered:
            if used_tokens + p.token_count > available_tokens:
                continue
            selected.append(p)
            used_tokens += p.token_count
        
        dropped_count = len(packets) - len(selected)
        return SelectionResult(selected, used_tokens, dropped_count)

    def _structure(
        self,
        selected_packets: List[ContextPacket],
        user_query: str,
        system_instructions: Optional[str] = None
    ) -> str:
        """Structure阶段：组织成结构化上下文模板
        
        Args:
            selected_packets: 选中的信息包列表
            user_query: 用户查询
            system_instructions: 系统指令（可选）
            
        Returns:
            结构化上下文字符串
        """
        sections = []
        
        # [Role & Policies] - 系统指令
        p0_packets = [p for p in selected_packets if p.metadata.get("type") == "instructions"]
        if p0_packets:
            role_section = "[Role & Policies]\n"
            # 合并所有系统指令内容
            system_content = "\n".join([p.content for p in p0_packets])
            
            # 添加关于引用使用的说明
            reference_guide = """
重要提示：你可以在上下文中看到一些引用信息，如文件列表或记忆ID。如果需要获取这些引用的详细内容，请使用相应的工具：
- 对于文件路径，使用 TerminalTool 执行 'cat <路径>' 查看文件内容。
- 对于记忆ID，使用 MemoryTool 的 'retrieve' 操作获取完整记忆。
这样，模型就会在需要时主动调用工具。
当模型调用工具（如TerminalTool）获取内容后，工具返回的结果应该作为新的消息加入到HistoryManager中，从而在下一轮构建上下文时被考虑。"""
            
            role_section += system_content + reference_guide
            sections.append(role_section)
        
        # [Task] - 当前任务
        sections.append(f"[Task]\n用户问题：{user_query}")
        
        # [State] - 任务状态
        p1_packets = [p for p in selected_packets if p.metadata.get("type") == "task_state"]
        if p1_packets:
            state_section = "[State]\n关键进展与未决问题：\n"
            state_section += "\n".join([p.content for p in p1_packets])
            sections.append(state_section)
        
        # [Evidence] - 事实证据
        p2_packets = [
            p for p in selected_packets
            if p.metadata.get("type") in {"related_memory", "knowledge_base", "retrieval", "tool_result"}
        ]
        if p2_packets:
            evidence_section = "[Evidence]\n事实与引用：\n"
            for p in p2_packets:
                evidence_section += f"\n{self._format_packet(p)}\n"
            sections.append(evidence_section)
        
        # [Context] - 辅助材料（历史等）
        p3_packets = [p for p in selected_packets if p.metadata.get("type") == "history"]
        if p3_packets:
            context_section = "[Context]\n对话历史与背景：\n"
            context_section += "\n".join([p.content for p in p3_packets])
            sections.append(context_section)
        
        # [Output] - 输出约束
        output_section = """[Output]
                            请按以下格式回答：
                            1. 结论（简洁明确）
                            2. 依据（列出支撑证据及来源）
                            3. 风险与假设（如有）
                            4. 下一步行动建议（如适用）"""
        sections.append(output_section)
        
        return "\n\n".join(sections)

    def _format_packet(self, packet: ContextPacket) -> str:
        """格式化单个信息包
        
        Args:
            packet: 信息包
            
        Returns:
            格式化后的字符串
        """
        if packet.packet_type == PacketType.FULL_CONTENT:
            return packet.content
        else:  # REFERENCE
            # 根据引用类型添加提示
            if packet.retrieval_tool == "terminal":
                return f"[文件系统] {packet.content}\n（如需查看文件内容，可使用 TerminalTool 执行 'cat <文件路径>'）"
            elif packet.retrieval_tool == "memory":
                return f"[记忆引用] {packet.content}\n（可使用 MemoryTool 检索详情）"
            else:
                return f"[引用] {packet.content}"

    def _compress(self, context: str) -> str:
        """Compress阶段：压缩与规范化
        
        Args:
            context: 原始上下文
            
        Returns:
            压缩后的上下文
        """
        if not self.config.enable_compression:
            return context
        
        current_tokens = self.token_counter.count_tokens(context)
        available_tokens = int(self.config.max_tokens * (1 - self.config.reserve_ratio))
        
        if current_tokens <= available_tokens:
            return context
        
        # 简单截断策略（保留前N个token）
        # 实际应用中可用LLM做高保真摘要
        print(f"⚠️ 上下文超预算 ({current_tokens} > {available_tokens})，执行截断")
        
        # 按段落截断，保留结构
        lines = context.split("\n")
        compressed_lines = []
        used_tokens = 0
        
        for line in lines:
            line_tokens = self.token_counter.count_tokens(line)
            if used_tokens + line_tokens > available_tokens:
                break
            compressed_lines.append(line)
            used_tokens += line_tokens
        
        return "\n".join(compressed_lines)
    
