"""
RAG系统接口定义
定义处理器、检索器和存储接口
"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from .document import Document
from llms.embeddings import get_text_embedder, get_dimension
try:
    from ..memorys.hybrid_memory_store import QdrantConnectionManager
except ImportError:
    from memorys.hybrid_memory_store import QdrantConnectionManager
class IRagProcessor(ABC):
    """
    RAG处理器接口，定义文档处理的标准流程
    """
    
    @abstractmethod
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """
        处理文档的标准化流程（解析、分块、向量化、存储）
        
        Args:
            documents: 输入文档列表
            
        Returns:
            处理后的文档列表
        """
        pass

    def _get_markitdown_instance(self):
        """
        获取配置好的MarkItDown实例用于文档转换。
        """
        try:
            from markitdown import MarkItDown
            return MarkItDown()
        except ImportError:
            print("[WARNING] MarkItDown未安装。请使用以下命令安装: pip install markitdown")
            return None

    def _is_markitdown_supported_format(self, path: str) -> bool:
        """
        检查文件格式是否被MarkItDown支持。
        支持: PDF, Office文档(docx, xlsx, pptx), HTML, 文本格式(txt, md, csv, json, xml)
        
        Args:
            path: 文件路径
            
        Returns:
            布尔值，表示文件格式是否受支持
        """
        import os
        ext = (os.path.splitext(path)[1] or '').lower()
        supported_formats = {
            # 文档格式
            #'.pdf',
            '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
            # 文本格式
            '.txt', '.md', '.csv', '.json', '.xml',
            # 网页格式
            '.html', '.htm'
        }
        return ext in supported_formats

    def _convert_to_markdown(self, path: str) -> str:
        """
        使用MarkItDown的通用文档阅读器，将任意支持的文件格式转换为markdown文本。
        
        Args:
            path: 文件路径
            
        Returns:
            转换后的markdown文本，如果转换失败则返回空字符串
        """
        import os
        
        # 检查文件是否存在
        if not os.path.exists(path):
            print(f"[WARNING] 文件不存在: {path}")
            return ""
        
        # 检查文件格式是否被支持
        if not self._is_markitdown_supported_format(path):
            print(f"[WARNING] 不支持的文件格式: {path}")
            return ""
        
        # 获取MarkItDown实例
        md_instance = self._get_markitdown_instance()
        if md_instance is None:
            # 如果MarkItDown不可用，使用备用读取器
            print(f"[INFO] 使用备用读取器处理文件: {path}")
            return self._fallback_text_reader(path)
        
        try:
            # 尝试使用MarkItDown转换
            result = md_instance.convert(path)
            text = getattr(result, "text_content", None)
            if isinstance(text, str) and text.strip():
                return text
            return ""
        except Exception as e:
            print(f"[WARNING] MarkItDown转换失败 {path}: {e}")
            # 出错时使用备用读取器
            return self._fallback_text_reader(path)

    def _fallback_text_reader(self, path: str) -> str:
        """
        当MarkItDown不可用时，用于基本文本文件的简单备用读取器。
        尝试使用UTF-8编码读取文件，如果失败则回退到latin-1编码。
        
        Args:
            path: 文件路径
            
        Returns:
            读取的文本内容，如果读取失败则返回空字符串
        """
        try:
            # 首先尝试使用UTF-8编码读取文件
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            # 如果UTF-8读取失败，则尝试使用latin-1编码
            try:
                with open(path, 'r', encoding='latin-1', errors='ignore') as f:
                    return f.read()
            except Exception:
                # 如果两种编码都读取失败，返回空字符串
                return ""

    def _is_cjk(self, ch: str) -> bool:
        """判断是否为CJK字符"""
        if not ch or len(ch) != 1:
            return False
        code = ord(ch)
        return (
            0x4E00 <= code <= 0x9FFF or   # CJK统一汉字
            0x3400 <= code <= 0x4DBF or   # CJK扩展A
            0x20000 <= code <= 0x2A6DF or # CJK扩展B
            0x2A700 <= code <= 0x2B73F or # CJK扩展C
            0x2B740 <= code <= 0x2B81F or # CJK扩展D
            0x2B820 <= code <= 0x2CEAF or # CJK扩展E
            0xF900 <= code <= 0xFAFF       # CJK兼容汉字
        )

    def _approx_token_len(self, text: str) -> int:
        """近似估计Token长度，支持中英文混合"""
        if not text:
            return 0
        # CJK字符按1 token计算
        cjk_count = sum(1 for ch in text if self._is_cjk(ch))
        # 其他字符按空白分词计算
        non_cjk_text = ''.join(ch for ch in text if not self._is_cjk(ch))
        non_cjk_tokens = len(non_cjk_text.split())
        return cjk_count + non_cjk_tokens

    def _detect_lang(self, sample: str) -> str:
        """
        检测文本的语言。
        
        Args:
            sample: 要检测的文本样本
            
        Returns:
            检测到的语言代码
        """
        try:
            from langdetect import detect
            return detect(sample[:1000]) if sample else "unknown"
        except Exception:
            return "unknown"

    def _split_paragraphs_with_headings(self, text: str) -> List[Dict]:
        """
        针对markdown格式的智能段落分割函数，它保留了文档的层次结构和元数据。
        输出每个段落附带其标题层级路径和位置信息的字典列表。
        
        Args:
            text: 输入的markdown文本
            
        Returns:
            包含段落信息的字典列表
        """
        lines = text.splitlines()
        heading_stack: List[str] = []
        paragraphs: List[Dict] = []
        buf: List[str] = []
        char_pos = 0
        
        def flush_buf(end_pos: int):
            if not buf:
                return
            content = "\n".join(buf).strip()
            if not content:
                return
            paragraphs.append({
                "content": content,
                "heading_path": " > ".join(heading_stack) if heading_stack else None,
                "start": max(0, end_pos - len(content)),
                "end": end_pos,
            })
        
        for ln in lines:
            raw = ln
            if raw.strip().startswith("#"):
                # 标题行
                flush_buf(char_pos)
                level = len(raw) - len(raw.lstrip('#'))
                title = raw.lstrip('#').strip()
                if level <= 0:
                    level = 1
                if level <= len(heading_stack):
                    heading_stack = heading_stack[:level-1]
                heading_stack.append(title)
                char_pos += len(raw) + 1
                continue
            # 段落累积
            if raw.strip() == "":
                flush_buf(char_pos)
                buf = []
            else:
                buf.append(raw)
            char_pos += len(raw) + 1
        
        flush_buf(char_pos)
        if not paragraphs:
            paragraphs = [{"content": text, "heading_path": None, "start": 0, "end": len(text)}]
        return paragraphs

    def _chunk_paragraphs(self, paragraphs: List[Dict], chunk_tokens: int, overlap_tokens: int) -> List[Dict]:
        """
        动态分块函数，专门用于将结构化段落组合成适合RAG处理的文本块。
        它不是简单的固定长度分块，而是智能地保持语义完整性和上下文连续性。
        
        Args:
            paragraphs: 段落列表
            chunk_tokens: 每个块的最大token数
            overlap_tokens: 块之间的重叠token数
            
        Returns:
            分块后的段落列表
        """
        chunks: List[Dict] = []
        cur: List[Dict] = []
        cur_tokens = 0
        i = 0
        while i < len(paragraphs):
            p = paragraphs[i]
            p_tokens = self._approx_token_len(p["content"]) or 1
            if cur_tokens + p_tokens <= chunk_tokens or not cur:
                cur.append(p)
                cur_tokens += p_tokens
                i += 1
            else:
                # 发出当前块
                content = "\n\n".join(x["content"] for x in cur)
                start = cur[0]["start"]
                end = cur[-1]["end"]
                heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)
                chunks.append({
                    "content": content,
                    "start": start,
                    "end": end,
                    "heading_path": heading_path,
                })
                # 通过保留尾部tokens来建立重叠部分
                if overlap_tokens > 0 and cur:
                    kept: List[Dict] = []
                    kept_tokens = 0
                    for x in reversed(cur):
                        t = self._approx_token_len(x["content"]) or 1
                        if kept_tokens + t > overlap_tokens:
                            break
                        kept.append(x)
                        kept_tokens += t
                    cur = list(reversed(kept))
                    cur_tokens = kept_tokens
                else:
                    cur = []
                    cur_tokens = 0
        if cur:
            content = "\n\n".join(x["content"] for x in cur)
            start = cur[0]["start"]
            end = cur[-1]["end"]
            heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)
            chunks.append({
                "content": content,
                "start": start,
                "end": end,
                "heading_path": heading_path,
            })
        return chunks

    def load_and_chunk_texts(self, paths: List[str], chunk_size: int = 800, chunk_overlap: int = 100, 
                             namespace: Optional[str] = None, source_label: str = "rag") -> List[Dict]:
        """
        使用MarkItDown的通用文档加载器和分块器。
        将所有支持的格式转换为markdown，然后智能地分块。
        
        Args:
            paths: 文件路径列表
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
            namespace: 命名空间
            source_label: 源标签
            
        Returns:
            分块后的文档字典列表
        """
        import os
        import hashlib
        
        print(f"[RAG] 通用加载器开始: 文件数量={len(paths)} 分块大小={chunk_size} 重叠={chunk_overlap} 命名空间={namespace or 'default'}")
        chunks: List[Dict] = []
        seen_hashes = set()
        
        for path in paths:
            if not os.path.exists(path):
                print(f"[WARNING] 文件不存在: {path}")
                continue
                
            print(f"[RAG] 处理中: {path}")
            ext = (os.path.splitext(path)[1] or '').lower()
            
            # 使用MarkItDown转换为markdown
            markdown_text = self._convert_to_markdown(path)
            if not markdown_text.strip():
                print(f"[WARNING] 未能从以下文件提取内容: {path}")
                continue
            
            lang = self._detect_lang(markdown_text)
            doc_id = hashlib.md5(f"{path}|{len(markdown_text)}".encode('utf-8')).hexdigest()
            
            # 始终使用markdown感知的分块以更好地保持结构
            para = self._split_paragraphs_with_headings(markdown_text)
            token_chunks = self._chunk_paragraphs(para, chunk_tokens=max(1, chunk_size), overlap_tokens=max(0, chunk_overlap))
            
            for ch in token_chunks:
                content = ch["content"]
                start = ch.get("start", 0)
                end = ch.get("end", start + len(content))
                norm = content.strip()
                if not norm:
                    continue
                    
                # 预处理内容以优化嵌入
                processed_content = self._preprocess_markdown_for_embedding(content)
                    
                content_hash = hashlib.md5(norm.encode('utf-8')).hexdigest()
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                
                chunk_id = hashlib.md5(f"{doc_id}|{start}|{end}|{content_hash}".encode('utf-8')).hexdigest()
                chunks.append({
                    "id": chunk_id,
                    "content": content,
                    "processed_content": processed_content,  # 添加预处理后的内容
                    "metadata": {
                        "source_path": path,
                        "file_ext": ext,
                        "doc_id": doc_id,
                        "lang": lang,
                        "start": start,
                        "end": end,
                        "content_hash": content_hash,
                        "namespace": namespace or "default",
                        "source": source_label,
                        "external": True,
                        "heading_path": ch.get("heading_path"),
                        "format": "markdown",  # 标记所有内容为markdown处理过的
                    },
                })
                
        print(f"[RAG] 通用加载器完成: 总分块数={len(chunks)}")
        return chunks

    def _preprocess_markdown_for_embedding(self, text: str) -> str:
        """
        预处理markdown文本以获得更好的嵌入质量。
        移除过多的标记同时保留语义内容。
        
        Args:
            text: 输入的markdown文本
            
        Returns:
            预处理后的文本
        """
        import re
        
        # 移除标题符号，但保留文本
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        
        # 移除链接，但保留链接文本
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        
        # 移除强调标记
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # 粗体
        text = re.sub(r'\*([^*]+)\*', r'\1', text)      # 斜体
        text = re.sub(r'`([^`]+)`', r'\1', text)        # 行内代码
        
        # 移除代码块，但保留内容
        text = re.sub(r'```[^\n]*\n([\s\S]*?)```', r'\1', text)
        
        # 移除过度的空白字符
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()

    def _is_likely_image_pdf(self, text: str) -> bool:
        """
        启发式判断PDF是否为图片型（扫描件）。
        图片型PDF提取的文本通常会有大量换行、短行，且缺乏连贯句子。
        
        Args:
            text: 从PDF中提取的文本内容
            
        Returns:
            布尔值，表示是否可能是图片型PDF
        """
        if not text:
            return True
        
        lines = text.splitlines()
        if len(lines) < 5:
            return False
        
        # 统计短行比例（长度小于20个字符）
        short_lines = sum(1 for line in lines if len(line.strip()) < 20)
        short_line_ratio = short_lines / len(lines)
        
        # 统计包含完整句子的行比例（以句号、感叹号、问号结尾）
        sentence_endings = sum(1 for line in lines if any(mark in line for mark in ['.', '。', '!', '！', '?', '？']))
        sentence_ratio = sentence_endings / len(lines) if len(lines) > 0 else 0
        
        # 判断逻辑：短行多且完整句子少，很可能是图片PDF
        return short_line_ratio > 0.7 and sentence_ratio < 0.2



class IRagRetriever(ABC):
    """
    RAG检索器接口，定义检索的标准流程
    """
    
    @abstractmethod
    def retrieve(self, query: str, pipeline_id: str, top_k: int = 5) -> List[Document]:
        """
        检索的标准化流程（查询向量化、检索、结果初步排序）
        
        Args:
            query: 查询文本
            pipeline_id: 管道ID
            top_k: 返回最相似的文档数量
            
        Returns:
            相似文档列表
        """
        pass

    def embed_query(self, query: str) -> List[float]:
        """
        使用统一嵌入模型嵌入查询。
        
        Args:
            query: 查询文本
            
        Returns:
            查询向量
        """
        # 使用统一嵌入器
        try:
            embedder = get_text_embedder()
            dimension = get_dimension(default=1024)  # 使用统一的维度获取
        except ImportError as e:
            print(f"[WARNING] 未找到嵌入器模块: {e}，使用模拟嵌入")
            # 模拟嵌入器
            class MockEmbedder:
                def encode(self, texts):
                    import random
                    return [random.random() for _ in range(1024)]
            embedder = MockEmbedder()
            dimension = 1024
        
        try:
            # 编码查询文本
            vec = embedder.encode(query)
            
            # 规范化为 List[float]
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            
            # 处理嵌套列表情况
            if isinstance(vec, list) and vec and isinstance(vec[0], (list, tuple)):
                vec = vec[0]  # 提取第一个向量（如果有嵌套）
            
            # 转换为float列表
            result = [float(x) for x in vec]
            
            # 检查维度
            if len(result) != dimension:
                print(f"[WARNING] 查询向量维度异常: 期望{dimension}, 实际{len(result)}")
                # 用零向量填充或截断
                if len(result) < dimension:
                    result.extend([0.0] * (dimension - len(result)))
                else:
                    result = result[:dimension]
            
            return result
        except Exception as e:
            print(f"[WARNING] 查询嵌入失败: {e}")
            # 返回零向量作为备选方案
            return [0.0] * dimension

    def search_vectors(self, store=None, query: str = "", top_k: int = 8,
                      rag_namespace: Optional[str] = None, only_rag_data: bool = True,
                      score_threshold: Optional[float] = None) -> List[Dict]:
        """
        使用统一嵌入和Qdrant搜索RAG向量。
        
        Args:
            store: 向量存储
            query: 查询文本
            top_k: 返回结果数量
            rag_namespace: RAG命名空间
            only_rag_data: 是否只搜索RAG数据
            score_threshold: 分数阈值
            
        Returns:
            搜索结果列表
        """
        if not query:
            return []
        
        # 使用统一嵌入器嵌入查询
        qv = self.embed_query(query)
        
        # 如果未提供存储，则创建默认Qdrant存储
        if store is None:
            try:
                from qdrant_client import QdrantClient
                import os
                
                # 获取Qdrant配置
                qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
                qdrant_api_key = os.getenv("QDRANT_API_KEY")
                
                store = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key,
                    prefer_grpc=False
                )
            except Exception as e:
                print(f"[ERROR] 连接Qdrant服务失败: {e}")
                return []
        
        # 构建过滤条件
        must_conditions = []
        
        if only_rag_data:
            must_conditions.extend([
                {"key": "is_rag_data", "match": {"value": True}},
                {"key": "data_source", "match": {"value": "rag_pipeline"}}
            ])
        
        if rag_namespace:
            must_conditions.append({"key": "rag_namespace", "match": {"value": rag_namespace}})
        
        try:
            # 使用Qdrant搜索相似向量
            from qdrant_client.http import models
            
            # 构建筛选条件
            search_filter = None
            if must_conditions:
                search_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key=cond["key"],
                            match=cond["match"]
                        ) for cond in must_conditions
                    ]
                )
            
            # 执行搜索
            search_results = store.search(
                collection_name="hello_agents_rag_vectors",
                query_vector=qv,
                query_filter=search_filter,
                limit=top_k,
                score_threshold=score_threshold or 0.0
            )
            
            # 转换结果格式
            results = []
            for hit in search_results:
                result_item = {
                    "id": hit.id,
                    "content": hit.payload.get("content", ""),
                    "metadata": hit.payload,
                    "similarity_score": hit.score
                }
                results.append(result_item)
                
            return results
        except Exception as e:
            print(f"[WARNING] RAG搜索失败: {e}")
            return []


class IRagStorage(ABC):
    """
    RAG存储接口，定义文档和向量的存储操作
    """
    
    def __init__(self, 
                 dimension: int = None, 
                 qdrant_url: str = None, 
                 qdrant_api_key: str = None,
                 qdrant_collection_name: str = "hello_agents_rag_vectors",
                 rag_namespace: str = "default"):
        """
        初始化存储接口
        
        Args:
            dimension: 向量维度
            qdrant_url: Qdrant服务URL
            qdrant_api_key: Qdrant服务API密钥
            qdrant_collection_name: Qdrant集合名称
            rag_namespace: RAG命名空间
        """
        self.dimension = dimension or 1024
        self.qdrant_url = qdrant_url or "http://localhost:6333"
        self.qdrant_api_key = qdrant_api_key
        self.qdrant_collection_name = qdrant_collection_name
        self.rag_namespace = rag_namespace
        self.store = self._create_default_vector_store(
            dimension=self.dimension,
            qdrant_url=self.qdrant_url,
            qdrant_api_key=self.qdrant_api_key
        )

    @abstractmethod
    def store_documents(self, pipeline_id: str, documents: List[Document]) -> bool:
        """
        存储文档到指定管道
        
        Args:
            pipeline_id: 管道ID
            documents: 要存储的文档列表
            
        Returns:
            是否存储成功
        """
        pass
    
    @abstractmethod
    def load_documents(self, pipeline_id: str) -> List[Document]:
        """
        从指定管道加载文档
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            文档列表
        """
        pass
    
    @abstractmethod
    def delete_pipeline(self, pipeline_id: str) -> bool:
        """
        删除指定管道的所有数据
        
        Args:
            pipeline_id: 管道ID
            
        Returns:
            是否删除成功
        """
        pass

    def _create_default_vector_store(self, dimension: int = None, qdrant_url: str = None, qdrant_api_key: str = None):
        """
        创建具有RAG优化设置的默认Qdrant向量存储。
        使用连接管理器避免重复连接。
        
        Args:
            dimension: 向量维度
            qdrant_url: Qdrant服务URL
            qdrant_api_key: Qdrant服务API密钥
            
        Returns:
            默认向量存储实例
        """
        # 如果未指定维度，则使用默认值1024
        if dimension is None:
            dimension = 1024  # 默认向量维度
        
        # 优先使用参数传入的qdrant配置，否则从环境变量获取，最后使用默认值
        import os
        if qdrant_url is None:
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        if qdrant_api_key is None:
            qdrant_api_key = os.getenv("QDRANT_API_KEY")
        
        # 使用连接管理器
        try:
                return QdrantConnectionManager.get_instance(
                    url=qdrant_url,
                    api_key=qdrant_api_key,
                    collection_name="hello_agents_rag_vectors",
                    vector_size=dimension,
                    distance="cosine"
                )
        except ImportError:
            print("[WARNING] Qdrant client未安装。请安装: pip install qdrant-client")
            # 如果Qdrant不可用，返回None或其他默认实现
            return None
        except Exception as e:
            print(f"[ERROR] 连接到Qdrant服务失败: {e}")
            return None

    def index_chunks(self, store=None, chunks: List[Dict] = None, cache_db: Optional[str] = None,
                     batch_size: int = 64, rag_namespace: str = "default") -> None:
        """
        使用统一嵌入和Qdrant索引markdown块。
        使用百炼 API并带有回退到sentence-transformers的功能。
        
        Args:
            store: 向量存储
            chunks: 文档块列表，每个块是一个字典，包含以下字段：
                   {
                       "id": "唯一标识符",
                       "content": "原始内容文本",
                       "processed_content": "可选，预处理后的内容（如果未提供则使用content）",
                       "metadata": {
                           "source_path": "源文件路径",
                           "file_ext": "文件扩展名",
                           "doc_id": "文档ID",
                           "lang": "文档语言",
                           "start": "起始位置",
                           "end": "结束位置",
                           "content_hash": "内容哈希值",
                           "namespace": "命名空间",
                           "source": "来源",
                           "external": "是否外部数据",
                           "heading_path": "标题路径",
                           "format": "格式"
                       }
                   }
            cache_db: 缓存数据库路径
            batch_size: 批处理大小
            rag_namespace: RAG命名空间
            
        Example:
            chunks = [
                {
                    "id": "chunk_001",
                    "content": "# 标题\\n这是文档内容...",
                    "processed_content": "标题 这是文档内容...",
                    "metadata": {
                        "source_path": "/path/to/doc.pdf",
                        "file_ext": ".pdf",
                        "doc_id": "doc_12345",
                        "lang": "zh",
                        "start": 0,
                        "end": 50,
                        "content_hash": "abc123...",
                        "namespace": "default",
                        "source": "rag",
                        "external": True,
                        "heading_path": " > 标题",
                        "format": "markdown"
                    }
                },
                # ... 更多chunks
            ]
        """
        if not chunks:
            print("[RAG] 没有待索引的块")
            return
        
        # 使用嵌入模块的统一嵌入器
        try:
            embedder = get_text_embedder()
            dimension = get_dimension(default=1024)  # 使用统一的维度获取
        except ImportError as e:
            print(f"[WARNING] 未找到嵌入器模块: {e}，使用模拟嵌入")
            # 模拟嵌入器
            class MockEmbedder:
                def encode(self, texts):
                    import random
                    return [[random.random() for _ in range(1024)] for _ in texts]
            embedder = MockEmbedder()
            dimension = 1024
        
        # 如果未提供存储，则创建默认Qdrant存储
        if store is None:
            store = self._create_default_vector_store(dimension)
            print(f"[RAG] 创建默认Qdrant存储，维度为 {dimension}")
        
        # 提取内容，假定文本已经过预处理
        processed_texts = []
        for c in chunks:
            # 检查是否已经有预处理后的内容，否则使用原始内容
            content = c.get("processed_content", c["content"])
            processed_texts.append(content)
        
        print(f"[RAG] 嵌入开始: 文本总数={len(processed_texts)} 批次大小={batch_size}")
        
        # 批量编码
        vecs: List[List[float]] = []
        for i in range(0, len(processed_texts), batch_size):
            part = processed_texts[i:i+batch_size]
            try:
                # 使用统一嵌入器直接编码（内部处理缓存）
                part_vecs = embedder.encode(part)
                
                # 规范化为 List[List[float]]
                if not isinstance(part_vecs, list):
                    # 单个numpy数组转为列表中的列表
                    if hasattr(part_vecs, "tolist"):
                        part_vecs = [part_vecs.tolist()]
                    else:
                        part_vecs = [list(part_vecs)]
                else:
                    # 检查是否是嵌套列表
                    if part_vecs and not isinstance(part_vecs[0], (list, tuple)) and hasattr(part_vecs[0], "__len__"):
                        # numpy数组列表 -> 转换每个数组
                        normalized_vecs = []
                        for v in part_vecs:
                            if hasattr(v, "tolist"):
                                normalized_vecs.append(v.tolist())
                            else:
                                normalized_vecs.append(list(v))
                        part_vecs = normalized_vecs
                    elif part_vecs and not isinstance(part_vecs[0], (list, tuple)):
                        # 单个向量被误判为列表，实际应该包装成[[...]]
                        if hasattr(part_vecs, "tolist"):
                            part_vecs = [part_vecs.tolist()]
                        else:
                            part_vecs = [list(part_vecs)]

                for v in part_vecs:
                    try:
                        # 确保向量是float列表
                        if hasattr(v, "tolist"):
                            v = v.tolist()
                        v_norm = [float(x) for x in v]
                        if len(v_norm) != dimension:
                            print(f"[WARNING] 向量维度异常: 期望{dimension}, 实际{len(v_norm)}")
                            # 用零向量填充或截断
                            if len(v_norm) < dimension:
                                v_norm.extend([0.0] * (dimension - len(v_norm)))
                            else:
                                v_norm = v_norm[:dimension]
                        vecs.append(v_norm)
                    except Exception as e:
                        print(f"[WARNING] 向量转换失败: {e}, 使用零向量")
                        vecs.append([0.0] * dimension)

            except Exception as e:
                print(f"[WARNING] 批次 {i} 编码失败: {e}")
                print(f"[RAG] 重试批次 {i} 并分解为更小的块...")
                
                # 尝试重试：将批次分解为更小的块
                success = False
                for j in range(0, len(part), 8):  # 更小的批次
                    small_part = part[j:j+8]
                    try:
                        import time
                        time.sleep(2)  # 等待2秒避免频率限制
                        
                        small_vecs = embedder.encode(small_part)
                        # 规范化为 List[List[float]]
                        if isinstance(small_vecs, list) and small_vecs and not isinstance(small_vecs[0], list):
                            small_vecs = [small_vecs]
                        
                        for v in small_vecs:
                            if hasattr(v, "tolist"):
                                v = v.tolist()
                            try:
                                v_norm = [float(x) for x in v]
                                if len(v_norm) != dimension:
                                    print(f"[WARNING] 向量维度异常: 期望{dimension}, 实际{len(v_norm)}")
                                    if len(v_norm) < dimension:
                                        v_norm.extend([0.0] * (dimension - len(v_norm)))
                                    else:
                                        v_norm = v_norm[:dimension]
                                vecs.append(v_norm)
                                success = True
                            except Exception as e2:
                                print(f"[WARNING] 小批次向量转换失败: {e2}")
                                vecs.append([0.0] * dimension)
                    except Exception as e2:
                        print(f"[WARNING] 小批次 {j//8} 仍然失败: {e2}")
                        # 为这个小批次创建零向量
                        for _ in range(len(small_part)):
                            vecs.append([0.0] * dimension)
                
                if not success:
                    print(f"[ERROR] 批次 {i} 完全失败，使用零向量")
            
            print(f"[RAG] 嵌入进度: {min(i+batch_size, len(processed_texts))}/{len(processed_texts)}")
        
        # 准备元数据
        metas: List[Dict] = []
        ids: List[str] = []
        for ch in chunks:
            meta = {
                "memory_id": ch["id"],
                "content": ch["content"],  # 保留原始内容
                "data_source": "rag_pipeline",  # RAG标识标签
                "rag_namespace": rag_namespace,
                "is_rag_data": True,  # 明确的RAG数据标记
            }
            # 合并块的元数据
            meta.update(ch.get("metadata", {}))
            metas.append(meta)
            ids.append(ch["id"])
        
        print(f"[RAG] Qdrant 批量上传开始: n={len(vecs)}")
        
        # 尝试将向量添加到存储中
        try:
            from qdrant_client.http.models import PointStruct
            import uuid
            
            # 准备点结构数据
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{ids[i]}_{rag_namespace}")),
                    vector=vecs[i],
                    payload=metas[i]
                )
                for i in range(len(vecs))
            ]
            
            # 批量上传到Qdrant
            store.upsert(
                collection_name="hello_agents_rag_vectors",
                points=points
            )
            
            print(f"[RAG] Qdrant 批量上传完成: {len(vecs)} 个向量已索引")
        except Exception as e:
            print(f"[RAG] Qdrant 批量上传失败: {e}")
            raise RuntimeError(f"向Qdrant索引向量失败: {e}")
