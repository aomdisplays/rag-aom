from typing import List, Literal, Optional  # 引入类型标注所需的类型
from pydantic import BaseModel, Field  # 引入Pydantic BaseModel与Field


class IngestRequest(BaseModel):  # 定义入库请求模型
    texts: str


class IngestResponse(BaseModel):  # 定义入库响应模型
    added: int = Field(..., description="成功入库的文本条数")  # 返回添加数量


class Source(BaseModel):  # 定义来源信息模型
    type: Literal["kb"] = Field(..., description="来源类型：kb知识库")  # 来源类型
    title: str = Field(..., description="来源标题或名称")  # 标题
    score: Optional[float] = Field(default=None, description="相似度或评分（若有）")  # 评分
    snippet: Optional[str] = Field(default=None, description="摘要或片段（若有）")  # 摘要


class QueryRequest(BaseModel):  # 定义查询请求模型
    message: str = Field(..., description="用户提出的问题")  # 用户问题
    top_k_kb: int = Field(4, description="知识库检索返回条数")  # 知识库topK


class QueryResponse(BaseModel):  # 定义查询响应模型
    answer: str = Field(..., description="生成的答案")  # 答案文本
    sources: List[Source] = Field(default_factory=list, description="回答引用的来源信息")  # 来源列表


# ========== Chat 对话模型 ==========
class ChatRequest(BaseModel):
    session_id: str = Field(..., description="会话ID（用于维护对话历史）")
    message: str = Field(..., description="用户当前消息")
    top_k_kb: int = Field(4, description="知识库检索返回条数")
    new_topic: Optional[bool] = Field(False, description="是否开启新话题；为true时会清空该会话历史")
    # 相关性过滤参数（可覆盖默认）
    top_n_history: Optional[int] = Field(None, description="展示到提示词中的历史条数上限")
    history_similarity_threshold: Optional[float] = Field(None, description="历史过滤相似度阈值 [0,1]")
    topic_similarity_threshold: Optional[float] = Field(None, description="自动判别是否新话题的相似度阈值 [0,1]")
    # token预算控制
    max_input_tokens: Optional[int] = Field(None, description="单次提示词输入token上限")
    # 图片输入（可选）：支持图片URL与Base64（data URI或纯b64）
    image_urls: Optional[List[str]] = Field(default=None, description="用户上传或引用的图片URL列表")
    images_base64: Optional[List[str]] = Field(default=None, description="用户上传的图片Base64数据列表")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="生成的答案")
    sources: List[Source] = Field(default_factory=list, description="引用的知识库来源")
    session_id: str = Field(..., description="会话ID")


class KbChunkItem(BaseModel):
    id: str = Field(..., description="分块ID")
    content: str = Field(..., description="分块内容")
    metadata: dict = Field(default_factory=dict, description="分块元数据")


class KbGroupedItem(BaseModel):
    source: str = Field(..., description="文件名或来源")
    count: int = Field(..., description="分块数量")
    chunks: Optional[List[KbChunkItem]] = Field(default=None, description="分块详情（仅在查看详情时返回）")


class KbGroupedListResponse(BaseModel):
    total: int = Field(..., description="总条数（文件/来源总数）")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页大小")
    items: List[KbGroupedItem] = Field(default_factory=list, description="当前页文件/来源列表")


class KbChunksResponse(BaseModel):
    source: str = Field(..., description="文件名或来源")
    total: int = Field(..., description="总分块数量")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页大小")
    chunks: List[KbChunkItem] = Field(default_factory=list, description="当前页分块详情列表")


class KbDeleteRequest(BaseModel):
    ids: Optional[List[str]] = Field(default=None, description="要删除的文档ID列表")
    file_names: Optional[List[str]] = Field(default=None, description="按文件名删除整文件的所有分块")


class KbDeleteResponse(BaseModel):
    deleted: int = Field(..., description="删除的条目数量（估算）")
