from typing import AsyncGenerator, Optional

from fastapi import APIRouter,Query
from fastapi.responses import StreamingResponse# 导入APIRouter用于定义路由
from app.schemas import  ChatRequest  # 导入请求与响应模型
from app.rag_chain import  answer_with_chat_rag_stream, \
    answer_with_rag_stream  # 导入RAG主流程函数
from app.config import settings  # 导入配置项

router = APIRouter(prefix="/query", tags=["query"])  # 创建路由实例，设置前缀与标签

@router.get("/ask/stream")
async def ask_question_stream(message: str = Query(...),
                              top_k_kb: Optional[int] = Query(None)):
    """
    流式返回RAG答案
    """
    top_k_kb = top_k_kb or settings.default_top_k_kb

    async def event_generator():
        async for chunk_json in answer_with_rag_stream(message, top_k_kb):
            yield f"data: {chunk_json}\n\n"

    headers = {
        "Access-Control-Allow-Origin": "http://127.0.0.1",  # 前端地址
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
    }

    return StreamingResponse(event_generator(), media_type="text/event-stream", headers=headers)

@router.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """
    流式聊天接口（SSE）
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        async for chunk in answer_with_chat_rag_stream(
                body.session_id,
                body.message,
                top_k_kb=body.top_k_kb or settings.default_top_k_kb,
                new_topic=bool(body.new_topic) if hasattr(body, "new_topic") else False,
                top_n_history=body.top_n_history,
                history_similarity_threshold=body.history_similarity_threshold,
                topic_similarity_threshold=body.topic_similarity_threshold,
                max_input_tokens=body.max_input_tokens,
        ):
            yield f"data: {chunk}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
