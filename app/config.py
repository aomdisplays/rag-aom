import os  # 导入os模块用于读取环境变量
from dotenv import load_dotenv  # 导入load_dotenv用于加载.env文件

# 加载.env文件中的环境变量
load_dotenv()  # 调用load_dotenv函数加载环境变量


class Settings:  # 定义Settings类用于集中管理配置
    """系统配置项"""  # 类的文档字符串，说明用途

    def __init__(self) -> None:  # 初始化方法
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")  # 读取OpenAI密钥
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")  # 嵌入模型名称
        self.chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o")  # 对话模型名称
        self.chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")  # 向量库持久化目录
        self.default_top_k_kb: int = int(os.getenv("DEFAULT_TOP_K_KB", "4"))  # 知识库检索默认topK
        # 知识库检索相似度阈值：低于此值的片段将被过滤掉（0.0-1.0，默认0.5）
        self.kb_similarity_threshold: float = float(os.getenv("KB_SIMILARITY_THRESHOLD", "0.5"))

        # OpenAI 配置
        self.openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")

        # 对话历史过滤与token预算默认值
        self.default_top_n_history: int = int(os.getenv("DEFAULT_TOP_N_HISTORY", "6"))
        self.default_history_similarity_threshold: float = float(
            os.getenv("DEFAULT_HISTORY_SIMILARITY_THRESHOLD", "0.3"))
        self.topic_similarity_threshold: float = float(os.getenv("TOPIC_SIMILARITY_THRESHOLD", "0.25"))
        # 构建提示的最大输入tokens（含系统/历史/知识库，不含期望输出）
        self.chat_max_input_tokens: int = int(os.getenv("CHAT_MAX_INPUT_TOKENS", "6000"))
        # 为安全预留的token边际
        self.token_margin: int = int(os.getenv("TOKEN_MARGIN", "500"))
        self.api_key: str = str(os.getenv("API_KEY", ""))
        self.redis_url: str = str(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
        self.embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "openai")
        self.hf_embedding_model: str = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

        self.oss_presign_endpoint: str = os.getenv("OSS_PRESIGN_ENDPOINT", "")
        self.oss_key_prefix: str = os.getenv("OSS_KEY_PREFIX", "")
        self.oss_access_key_id: str = os.getenv("OSS_ACCESS_KEY_ID", "")
        self.oss_access_key_secret: str = os.getenv("OSS_ACCESS_KEY_SECRET", "")
        self.oss_endpoint: str = os.getenv("OSS_ENDPOINT", "")
        self.oss_bucket: str = os.getenv("OSS_BUCKET", "")
        self.oss_public_host: str = os.getenv("OSS_PUBLIC_HOST", "")


# 创建全局设置实例，供其他模块导入使用
settings = Settings()  # 实例化Settings并暴露为模块变量
