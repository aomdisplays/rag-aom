from typing import Optional  # 导入Optional类型用于可选参数类型标注
import httpx  # 导入httpx用于自定义客户端以支持代理
from langchain_core.embeddings import Embeddings  # 抽象嵌入接口
from langchain_openai import OpenAIEmbeddings  # OpenAI 嵌入
from app.config import settings  # 导入全局配置settings读取环境变量

_embedder: Optional[Embeddings] = None  # 定义模块级缓存变量用于保存嵌入模型实例


def get_embedder() -> Embeddings:  # 定义获取嵌入模型的函数，返回实现Embeddings接口的实例
    global _embedder  # 声明使用模块级全局变量
    if _embedder is None:  # 如果缓存中还没有实例
        http_client = None
        proxy = settings.proxy_url.strip() if settings.proxy_url else None
        if proxy and not proxy.startswith(("http://", "https://", "socks5://")):
            proxy = None
        if proxy:
            try:
                http_client = httpx.Client(proxy=settings.proxy_url, timeout=60)  # type: ignore[arg-type]
            except TypeError:
                http_client = httpx.Client(proxies=settings.proxy_url, timeout=60)
        kwargs = {
            "model": settings.embedding_model,
            "api_key": settings.openai_api_key,
            "http_client": http_client,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        _embedder = OpenAIEmbeddings(**kwargs)
    return _embedder  # 返回嵌入模型实例
