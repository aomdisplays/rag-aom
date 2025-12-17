# RAG-AOM - 智能知识库问答系统

基于 RAG (Retrieval-Augmented Generation) 技术的企业级知识库问答系统，专为 AomDisplay 展示产品商城打造。系统支持多模态输入（文本+图片）、分层检索、会话管理和 AI 图片生成功能。

[![FastAPI](https://img.shields.io/badge/FastAPI-0.116.1-009688.svg)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.27-1C3C3C.svg)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.0.17-FF6F00.svg)](https://www.trychroma.com/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](https://www.python.org/)

## ✨ 核心特性

### 🔍 智能检索
- **分层检索架构**：优先级检索机制（FAQ → 产品 → 分类 → 其他）
- **语义去重**：自动识别并合并重复内容
- **文档分块合并**：智能合并同一文档的多个分块，保证信息完整性
- **相似度过滤**：可配置的相似度阈值，确保检索质量

### 🧠 RAG 增强生成
- **知识库增强**：基于向量检索的上下文增强
- **会话管理**：基于嵌入相似度的智能历史过滤
- **Token 预算管理**：智能控制输入 token 数量

### 📁 文档处理
- **多格式支持**：TXT, MD, PDF, DOCX, CSV
- **智能分块**：语义分块算法，保持内容完整性
- **实体识别**：自动提取产品、分类、FAQ、文章等实体信息
- **元数据丰富**：自动填充分类路径、产品关联等元数据

### 🎨 多模态能力
- **图片理解**：支持用户上传图片进行问答
- **AI 图片生成**：集成 GPT-Image-1 模型生成产品展示图
- **OSS 图片管理**：支持阿里云 OSS 图片上传和管理

### 🔄 流式响应
- **SSE 流式输出**：实时流式返回答案
- **分块传输**：提升用户体验，降低等待时间
- **事件驱动**：支持文本、图片生成等多种事件类型

### 🛡️ 安全与性能
- **内容审核**：集成 OpenAI Moderation API
- **嵌入缓存**：LRU 缓存减少重复计算
- **分块查询缓存**：优化分块合并性能
- **会话数量限制**：防止内存溢出

## 🏗️ 系统架构

```
rag-aom/
├── app/                      # 应用核心代码
│   ├── config.py            # 配置管理（环境变量加载）
│   ├── schemas.py           # Pydantic 数据模型
│   ├── rag_chain.py         # RAG 核心逻辑（检索+生成）
│   ├── routers/             # FastAPI 路由
│   │   ├── query.py         # 问答接口（/query）
│   │   └── kb_router.py     # 知识库管理接口（/kb）
│   ├── services/            # 核心服务
│   │   ├── embedding.py     # 嵌入模型（OpenAI/HuggingFace）
│   │   ├── vectorstore.py   # 向量存储（ChromaDB）
│   │   └── file_loader.py   # 文件加载与分块
│   └── middleware/          # 中间件
│       └── auth_middleware.py # API 认证中间件
├── data/                    # 数据持久化目录
│   └── chroma/              # ChromaDB 向量库数据
├── main.py                  # FastAPI 应用入口
├── requirements.txt         # Python 依赖
└── .env                     # 环境变量配置
```

### 核心组件

#### 1. **嵌入层（Embedding）**
- 支持 OpenAI Embeddings（text-embedding-3-small）
- 支持 HuggingFace Sentence Transformers（本地部署）
- 全局 LRU 缓存（5000 条记录）

#### 2. **向量存储（Vector Store）**
- 基于 ChromaDB 的持久化向量库
- 支持元数据过滤（按文件名、实体类型等）
- 分页查询与批量删除
- 智能分块合并算法

#### 3. **RAG 链（RAG Chain）**
- 知识库问答：
  - `answer_with_rag_stream`：知识库问答
- 嵌入相似度计算（NumPy 向量化加速）
- 会话历史过滤（相似度阈值 + Top-N）

#### 4. **文件加载器（File Loader）**
- HTML/Markdown 清理
- 结构化内容提取（键值对识别）
- 实体信息提取（产品 ID、分类 ID、图片 URL 等）
- 语义分块算法（保持字段完整性）

## 📦 安装部署

### 环境要求
- Python 3.11+
- 8GB+ RAM（推荐 16GB）
- 磁盘空间：5GB+（用于向量库存储）

### 1. 克隆项目
```bash
git clone <repository-url>
cd rag-aom
```

### 2. 安装依赖
```bash
# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置环境变量

创建 `.env` 文件并配置以下参数：

```env
# ========== OpenAI 配置 ==========
OPENAI_API_KEY=sk-xxx                          # OpenAI API 密钥（必填）
OPENAI_BASE_URL=https://api.openai.com/v1    # OpenAI API 地址（可选）
EMBEDDING_MODEL=text-embedding-3-small        # 嵌入模型
CHAT_MODEL=gpt-4o                             # 对话模型

# ========== 嵌入模型配置 ==========
EMBEDDING_BACKEND=openai                       # openai 或 hf
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2  # HuggingFace 模型（EMBEDDING_BACKEND=hf 时使用）

# ========== 向量库配置 ==========
CHROMA_PERSIST_DIR=./data/chroma              # ChromaDB 持久化目录
DEFAULT_TOP_K_KB=4                            # 知识库检索默认数量
KB_SIMILARITY_THRESHOLD=0.5                   # 知识库相似度阈值（0-1）

# ========== 会话管理配置 ==========
DEFAULT_TOP_N_HISTORY=6                       # 历史消息最大数量
DEFAULT_HISTORY_SIMILARITY_THRESHOLD=0.3      # 历史相似度阈值
TOPIC_SIMILARITY_THRESHOLD=0.25               # 新话题判定阈值

# ========== Token 预算配置 ==========
CHAT_MAX_INPUT_TOKENS=6000                    # 最大输入 token 数
TOKEN_MARGIN=500                              # Token 安全边际

# ========== Redis 配置（可选）==========
REDIS_URL=redis://localhost:6379/0           # Redis 连接地址

# ========== OSS 配置（图片上传）==========
OSS_ACCESS_KEY_ID=your_access_key            # 阿里云 OSS AccessKey
OSS_ACCESS_KEY_SECRET=your_secret_key        # 阿里云 OSS SecretKey
OSS_ENDPOINT=oss-cn-hangzhou.aliyuncs.com    # OSS Endpoint
OSS_BUCKET=your-bucket-name                  # OSS Bucket 名称
OSS_KEY_PREFIX=rag-aom/images               # 文件存储前缀
OSS_PUBLIC_HOST=https://your-cdn.com         # CDN 地址（可选）
```

### 4. 启动服务
```bash
# 开发模式（带热重载）
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 生产模式
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

访问地址：
- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/

## 🚀 快速开始

### 1. 导入知识库数据

#### 方式一：上传文件
```bash
curl -X POST "http://localhost:8000/kb/ingest/files" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@product_data.csv" \
  -F "files=@faq_data.csv"
```

#### 方式二：添加文本
```bash
curl -X POST "http://localhost:8000/kb/ingest/texts" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": "产品名称: LED显示屏\n产品描述: 高清晰度室内LED显示屏..."
  }'
```

### 2. 知识库问答

#### 简单问答（GET - SSE 流式）
```bash
curl -N "http://localhost:8000/query/ask/stream?message=推荐几款户外LED显示屏&top_k_kb=5"
```

#### 多轮对话（GET - SSE 流式）
```bash
curl -N "http://localhost:8000/query/chat/stream?message=LED显示屏有哪些优势&session_id=user123&top_k_kb=4"
```

#### 带图片输入
```bash
curl -N "http://localhost:8000/query/chat/stream?message=这个显示屏适合什么场景&session_id=user123&image_urls=https://example.com/image.jpg"
```

### 3. 管理知识库

#### 查看知识库列表
```bash
curl "http://localhost:8000/kb/?page=1&page_size=20"
```

#### 查看文件分块详情
```bash
curl "http://localhost:8000/kb/chunks/dev_product.csv?page=1&page_size=10"
```

#### 删除知识库文档
```bash
# 按文件名删除
curl -X POST "http://localhost:8000/kb/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "file_names": ["old_product.csv", "outdated_faq.txt"]
  }'

# 按 ID 删除
curl -X POST "http://localhost:8000/kb/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "ids": ["doc_id_123", "doc_id_456"]
  }'
```

## 📡 API 接口文档

### 问答接口（/query）

#### `GET /query/ask/stream`
流式知识库问答（不依赖历史）

**参数：**
- `message` (string, required): 用户问题
- `top_k_kb` (int, optional): 知识库检索数量，默认 4
- `session_id` (string, optional): 会话 ID
- `image_urls` (string, optional): 图片 URL，逗号分隔
- `images_base64` (string, optional): Base64 图片，逗号分隔

**响应：** SSE 流式事件
```json
data: {"type": "chunk", "text": "根据您的需求..."}
data: {"type": "done", "answer": "完整答案"}
```

#### `GET /query/chat/stream`
流式多轮对话问答（带历史管理）

**参数：**（同上 + 以下）
- `top_n_history` (int, optional): 历史消息上限
- `history_similarity_threshold` (float, optional): 历史相似度阈值
- `topic_similarity_threshold` (float, optional): 新话题阈值
- `max_input_tokens` (int, optional): 最大输入 token 数

**响应：** SSE 流式事件
```json
data: {"type": "chunk", "text": "LED显示屏的主要优势包括..."}
data: {"type": "image_generation.completed", "url": "https://..."}
data: {"type": "done", "answer": "完整答案"}
```

#### `POST /query/upload_image`
获取图片上传签名 URL

**请求体：**
```json
{
  "filename": "product_image.jpg",
  "content_type": "image/jpeg",
  "expires": 300
}
```

**响应：**
```json
{
  "method": "PUT",
  "upload_url": "https://oss.aliyuncs.com/...",
  "public_url": "https://cdn.example.com/...",
  "key": "rag-aom/images/product_image.jpg",
  "expires": 300
}
```

### 知识库管理接口（/kb）

#### `GET /kb/`
分页查询知识库文件列表

**参数：**
- `page` (int): 页码，从 1 开始
- `page_size` (int): 每页大小，默认 20，最大 200
- `file_name` (string, optional): 按文件名过滤

**响应：**
```json
{
  "total": 10,
  "page": 1,
  "page_size": 20,
  "items": [
    {
      "source": "dev_product.csv",
      "count": 1523
    }
  ]
}
```

#### `GET /kb/chunks/{source}`
查看指定文件的分块详情

**参数：**
- `source` (string, path): 文件名或来源
- `page` (int): 页码
- `page_size` (int): 每页大小

**响应：**
```json
{
  "source": "dev_product.csv",
  "total": 1523,
  "page": 1,
  "page_size": 20,
  "chunks": [
    {
      "id": "chunk_id_123",
      "content": "产品名称: LED显示屏...",
      "metadata": {
        "file_name": "dev_product.csv",
        "doc_type": "product",
        "product_id": "12345"
      }
    }
  ]
}
```

#### `POST /kb/ingest/texts`
添加文本到知识库

**请求体：**
```json
{
  "texts": "产品名称: LED显示屏\n产品描述: 高清晰度..."
}
```

**响应：**
```json
{
  "added": 1
}
```

#### `POST /kb/ingest/files`
批量上传文件到知识库

**请求体：** `multipart/form-data`
- `files`: 文件列表（支持 .txt, .md, .pdf, .docx, .csv）

**响应：**
```json
{
  "added": 152
}
```

#### `POST /kb/delete`
删除知识库文档

**请求体：**
```json
{
  "ids": ["doc_id_1", "doc_id_2"],         // 按 ID 删除
  "file_names": ["old_file.csv"]           // 按文件名删除
}
```

**响应：**
```json
{
  "deleted": 150
}
```

## 🔧 高级配置

### 分层检索优先级

系统支持 4 种文档类型的分层检索：

1. **FAQ 文档**：占比 25%（至少 1 条）
2. **产品文档**：占比 50%（至少 1 条）
3. **分类文档**：占比 25%（至少 1 条，优先关联分类）
4. **其他文档**：填充剩余空间

可通过修改 `app/services/vectorstore.py` 中的 `search_texts_with_scores` 函数调整优先级。

### 语义分块算法

文件加载器支持两种分块模式：

1. **结构化分块**：保持字段完整性（适用于 CSV、结构化文本）
2. **语义分块**：按段落、句子分割（适用于长文档）

配置参数：
- `chunk_size`: 最大分块大小（默认 1500）
- `chunk_overlap`: 分块重叠（默认 200）

### 会话历史过滤

基于嵌入相似度过滤历史消息，减少无关上下文：

```python
# 配置参数
DEFAULT_TOP_N_HISTORY=6                      # 最多保留 6 条历史
DEFAULT_HISTORY_SIMILARITY_THRESHOLD=0.3     # 相似度 >= 0.3 的消息
TOPIC_SIMILARITY_THRESHOLD=0.25              # 相似度 < 0.25 判定为新话题
```

### 嵌入模型切换

#### 使用 OpenAI Embeddings
```env
EMBEDDING_BACKEND=openai
EMBEDDING_MODEL=text-embedding-3-small
```

#### 使用 HuggingFace 本地模型
```env
EMBEDDING_BACKEND=hf
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## 📊 数据格式规范

### CSV 文件格式

系统自动识别以下字段：

#### 产品数据（dev_product.csv）
```csv
productId,productName,productDescription,categoryId,categoryIds,imageUrl,imageUrls
12345,LED显示屏,高清晰度室内LED显示屏,100,"100,200",https://cdn.com/img1.jpg,"https://cdn.com/img1.jpg,https://cdn.com/img2.jpg"
```

#### 分类数据（dev_category.csv）
```csv
categoryId,categoryName,categoryDescription,categoryFullPath
100,室内显示屏,适用于室内场景的LED显示屏,首页 > 显示屏 > 室内显示屏
```

#### FAQ 数据（dev_faq.csv）
```csv
faqId,question,answer,productIds,categoryIds,faqTypes
1,LED显示屏有哪些优势？,LED显示屏具有高亮度、低功耗...,12345,100,产品咨询
```

#### 文章数据（dev_article.csv）
```csv
articleId,articleTitle,articleContent,imageUrl
1,LED显示屏安装指南,本文介绍LED显示屏的安装步骤...,https://cdn.com/article1.jpg
```

### 元数据字段

系统自动提取以下元数据：

- `doc_type`: 文档类型（product/category/faq/article/other）
- `product_id` / `product_ids`: 产品 ID
- `category_id` / `category_ids`: 分类 ID
- `faq_id`: FAQ ID
- `article_id`: 文章 ID
- `image_url` / `image_urls`: 图片 URL
- `category_path`: 分类路径
- `chunk_index` / `total_chunks`: 分块索引信息

## 🧪 测试与调试

### 日志配置

系统使用 Python `logging` 模块，可通过以下方式查看日志：

```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_aom.vectorstore")
```

### 常见问题排查

#### 1. ChromaDB 连接失败
```bash
# 检查持久化目录权限
ls -la ./data/chroma

# 清空向量库（谨慎操作）
rm -rf ./data/chroma/*
```

#### 2. 嵌入计算过慢
```bash
# 切换到本地 HuggingFace 模型
EMBEDDING_BACKEND=hf
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

#### 3. OpenAI API 超时
```bash
# 增加超时时间（修改 rag_chain.py）
async with httpx.AsyncClient(timeout=300) as client:
```

## 🛠️ 开发指南

### 添加新的文档类型

1. 在 `file_loader.py` 中扩展 `_extract_entity_type_and_id` 函数
2. 在 `split_documents` 函数中添加新类型的分组逻辑
3. 在 `vectorstore.py` 的 `search_texts_with_scores` 中调整分层检索优先级

### 自定义提示词

修改 `rag_chain.py` 中的 `build_prompt` 函数：

```python
def build_prompt(question: str, kb_snippets: List[str]) -> str:
    kb_block = "\n".join([f"[知识库]{i + 1}. {s}" for i, s in enumerate(kb_snippets)])
    prompt = (
        "你是 AomDisplay 的智能客服助手...\n"
        f"{kb_block}\n\n"
        f"用户问题: {question}\n"
        "最终答案:"
    )
    return prompt
```

### 扩展路由

在 `app/routers/` 目录下创建新路由文件：

```python
from fastapi import APIRouter

router = APIRouter(prefix="/custom", tags=["custom"])

@router.get("/endpoint")
async def custom_endpoint():
    return {"message": "Custom endpoint"}
```

并在 `main.py` 中注册：

```python
from app.routers.custom_router import router as custom_router
app.include_router(custom_router)
```

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 开发流程

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

### 代码规范

- 遵循 PEP 8 代码风格
- 添加必要的类型注解
- 编写清晰的注释（中文）
- 添加单元测试

## 📄 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。

## 📞 联系方式

如有问题或建议，欢迎通过以下方式联系：

- 项目地址：https://github.com/your-org/rag-aom
- Issue Tracker：https://github.com/your-org/rag-aom/issues

## 🙏 致谢

本项目基于以下优秀开源项目构建：

- [FastAPI](https://fastapi.tiangolo.com/) - 高性能 Web 框架
- [LangChain](https://www.langchain.com/) - LLM 应用开发框架
- [ChromaDB](https://www.trychroma.com/) - 嵌入式向量数据库
- [OpenAI](https://openai.com/) - GPT 系列模型
- [Sentence Transformers](https://www.sbert.net/) - 句子嵌入模型

---

**注意：** 本项目仅供学习和研究使用，请勿用于商业用途。使用 OpenAI API 需遵守其使用条款。
