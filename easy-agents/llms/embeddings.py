"""
统一嵌入模块（实现 + 提供器）

说明（中文）：
- 提供统一的文本嵌入接口与多实现：Ollama、OpenAI、TF-IDF兜底。
- 暴露 get_text_embedder()/get_dimension()/refresh_embedder() 供各记忆类型统一使用。
- 通过环境变量优先级：ollama > openai > tfidf。

环境变量：
- EMBED_MODEL_TYPE: "ollama" | "openai" | "tfidf"（默认 ollama）
- EMBED_MODEL_NAME: 模型名称（ollama默认 mxbai-embed-large；openai默认 text-embedding-ada-002）
- EMBED_API_KEY: Embedding API Key（统一命名）
- EMBED_BASE_URL: Embedding Base URL（统一命名，可选）
"""

from typing import List, Union, Optional
import threading
import os
import numpy as np


# ==============
# 抽象与实现
# ==============

class EmbeddingModel:
    """嵌入模型基类（最小接口）"""

    def encode(self, texts: Union[str, List[str]]):
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        raise NotImplementedError


class OllamaEmbedding(EmbeddingModel):
    """Ollama嵌入模型实现（使用mxbai-embed-large）"""

    def __init__(self, model_name: str = "mxbai-embed-large", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self._dimension = 1024  # mxbai-embed-large的典型维度
        self._init_model()

    def _init_model(self):
        try:
            import ollama
            # 尝试连接Ollama服务并验证模型可用性
            response = ollama.embeddings(model=self.model_name, prompt="test")
            if 'embedding' in response:
                self._dimension = len(response['embedding'])
        except Exception as e:
            print(f"Ollama模型初始化失败: {e}")
            raise

    def encode(self, texts: Union[str, List[str]]):
        import ollama
        
        if isinstance(texts, str):
            inputs = [texts]
            single = True
        else:
            inputs = list(texts)
            single = False

        embeddings = []
        for text in inputs:
            try:
                response = ollama.embeddings(model=self.model_name, prompt=text)
                embeddings.append(np.array(response['embedding']))
            except Exception as e:
                print(f"Ollama嵌入生成失败: {e}")
                # 返回零向量作为备选
                embeddings.append(np.zeros(self._dimension))

        if single:
            return embeddings[0]
        return embeddings

    @property
    def dimension(self) -> int:
        return int(self._dimension or 0)


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI兼容的嵌入模型实现"""

    def __init__(self, model_name: str = "text-embedding-ada-002", api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or "https://api.openai.com/v1"
        self._dimension = None
        self._init_client()
        # 探测实际维度
        test = self.encode("health check")
        self._dimension = len(test) if isinstance(test, np.ndarray) else 1536  # 默认维度

    def _init_client(self):
        if not self.api_key:
            raise ValueError("OpenAI API密钥未设置，请提供api_key参数或设置OPENAI_API_KEY环境变量")

    def encode(self, texts: Union[str, List[str]]):
        import requests
        
        if isinstance(texts, str):
            inputs = [texts]
            single = True
        else:
            inputs = list(texts)
            single = False

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "input": inputs,
            "model": self.model_name
        }

        url = f"{self.base_url.rstrip('/')}/embeddings"
        response = requests.post(url, headers=headers, json=payload, timeout=30)

        if response.status_code != 200:
            raise RuntimeError(f"OpenAI嵌入调用失败: {response.status_code} {response.text}")

        data = response.json()
        embeddings_data = data.get("data", [])
        
        # 提取嵌入向量
        embeddings = [np.array(item["embedding"]) for item in embeddings_data]
        
        if single:
            return embeddings[0]
        return embeddings

    @property
    def dimension(self) -> int:
        return int(self._dimension or 0)


class TFIDFEmbedding(EmbeddingModel):
    """TF-IDF 简易兜底（在无深度模型时保证可用）"""

    def __init__(self, max_features: int = 1000):
        self.max_features = max_features
        self._vectorizer = None
        self._is_fitted = False
        self._dimension = max_features
        self._init_vectorizer()

    def _init_vectorizer(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(max_features=self.max_features, stop_words='english')
        except ImportError:
            raise ImportError("请安装 scikit-learn: pip install scikit-learn")

    def fit(self, texts: List[str]):
        """训练TF-IDF模型"""
        pass

    def encode(self, texts: Union[str, List[str]]):
        """编码文本为向量"""
        pass

    @property
    def dimension(self) -> int:
        """返回向量维度"""
        return self._dimension


# ==============
# 工厂与回退
# ==============

def create_embedding_model(model_type: str = "ollama", **kwargs) -> EmbeddingModel:
    """创建嵌入模型实例

    model_type: "ollama" | "openai" | "tfidf"
    kwargs: model_name, api_key, base_url
    """
    if model_type in ("ollama", "ollama-embed"):
        return OllamaEmbedding(**kwargs)
    elif model_type in ("openai", "openai-compatible"):
        return OpenAIEmbedding(**kwargs)
    elif model_type == "tfidf":
        return TFIDFEmbedding(**kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def create_embedding_model_with_fallback(preferred_type: str = "ollama", **kwargs) -> EmbeddingModel:
    """带回退的创建：ollama -> openai -> tfidf"""
    fallback = ["ollama", "openai", "tfidf"]
    # 将首选放最前
    if preferred_type in fallback:
        fallback.remove(preferred_type)
        fallback.insert(0, preferred_type)
    for t in fallback:
        try:
            return create_embedding_model(t, **kwargs)
        except Exception as e:
            print(f"尝试 {t} 模型失败: {e}")
            continue
    raise RuntimeError("所有嵌入模型都不可用，请安装依赖或检查配置")


# ==================
# Provider（单例）
# ==================

_lock = threading.RLock()
_embedder: Optional[EmbeddingModel] = None


def _build_embedder() -> EmbeddingModel:
    """根据环境变量构建嵌入模型"""
    preferred = os.getenv("EMBED_MODEL_TYPE", "ollama").strip()
    # 根据提供商选择默认模型
    default_model = "mxbai-embed-large" if preferred == "ollama" else "text-embedding-ada-002"
    model_name = os.getenv("EMBED_MODEL_NAME", default_model).strip()
    kwargs = {}
    if model_name:
        kwargs["model_name"] = model_name
    # 仅使用统一命名
    api_key = os.getenv("EMBED_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    base_url = os.getenv("EMBED_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return create_embedding_model_with_fallback(preferred_type=preferred, **kwargs)


def get_text_embedder() -> EmbeddingModel:
    """获取全局共享的文本嵌入实例（线程安全单例）"""
    global _embedder
    if _embedder is not None:
        return _embedder
    with _lock:
        if _embedder is None:
            _embedder = _build_embedder()
        return _embedder


def get_dimension(default: int = 384) -> int:
    """获取统一向量维度（失败回退默认值）"""
    try:
        return int(getattr(get_text_embedder(), "dimension", default))
    except Exception:
        return int(default)


def refresh_embedder() -> EmbeddingModel:
    """强制重建嵌入实例（可用于动态切换环境变量）"""
    global _embedder
    with _lock:
        _embedder = _build_embedder()
        return _embedder