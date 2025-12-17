from typing import AsyncGenerator, Optional, List

from fastapi import APIRouter,Query, Body
from fastapi.responses import StreamingResponse, JSONResponse
import typing
from app.schemas import  ChatRequest  # 导入请求与响应模型
from app.rag_chain import answer_with_rag_stream, generate_followup_questions  # 导入RAG主流程函数与建议生成
from app.config import settings  # 导入配置项
from app.services.vectorstore import search_texts_with_scores

router = APIRouter(prefix="/query", tags=["query"])  # 创建路由实例，设置前缀与标签

# 通用工具函数
def _split_csv(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(',') if isinstance(x, str) and x.strip()]

def _is_valid_image_url(u: str) -> bool:
    if not isinstance(u, str):
        return False
    u = u.strip()
    if not u:
        return False
    if len(u) > 2048:
        return False
    lower = u.lower()
    if lower.startswith("file:") or lower.startswith("javascript:") or lower.startswith("data:"):
        return False
    return u.startswith("http://") or u.startswith("https://")

@router.get("/ask/stream")
async def ask_question_stream(
        message: str = Query(...),
        top_k_kb: Optional[int] = Query(None),
        session_id: Optional[str] = Query(None),
        new_topic: Optional[bool] = Query(False),
        top_n_history: Optional[int] = Query(None),
        history_similarity_threshold: Optional[float] = Query(None),
        topic_similarity_threshold: Optional[float] = Query(None),
        image_urls: Optional[str] = Query(None),
        images_base64: Optional[str] = Query(None),
):
    """
    流式返回RAG答案
    """
    top_k_kb = top_k_kb or settings.default_top_k_kb

    # 使用模块级工具函数

    async def event_generator():
        # 过滤非法 URL
        _urls = [u for u in _split_csv(image_urls) if _is_valid_image_url(u)]
        _b64s = _split_csv(images_base64)
        async for chunk_json in answer_with_rag_stream(
                message,
                top_k_kb,
                session_id=session_id,
                new_topic=bool(new_topic),
                top_n_history=top_n_history,
                history_similarity_threshold=history_similarity_threshold,
                topic_similarity_threshold=topic_similarity_threshold,
                image_urls=_urls,
                images_base64=_b64s,
        ):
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

@router.get("/suggest")
async def suggest_questions(
        question: str = Query(..., description="原始问题"),
        answer: Optional[str] = Query(None, description="模型最终答案，可选"),
        top_k_kb: Optional[int] = Query(None, description="检索知识片段数量"),
):
    """非流式接口：仅返回3个建议问题。

    - 若未提供answer，将基于检索的KB片段和原始问题生成建议。
    - 始终依赖模型生成，不人工手写规则。
    """
    top_k = top_k_kb or settings.default_top_k_kb
    pairs = search_texts_with_scores(question, top_k=top_k)
    kb_snippets = [d.page_content for (d, _) in pairs]
    suggestions = await generate_followup_questions(question, answer or "", kb_snippets)
    return JSONResponse(content={"suggestions": suggestions})

@router.post("/upload_image")
async def upload_image(
        filename: str = Body(...),
        content_type: typing.Optional[str] = Body(None),
        expires: typing.Optional[int] = Body(300),
):
    safe_name = (filename or "image").replace("/", "_").replace("\\", "_")
    key = f"{settings.oss_key_prefix}/{safe_name}"
    if not (settings.oss_access_key_id and settings.oss_access_key_secret and settings.oss_endpoint and settings.oss_bucket):
        return JSONResponse(status_code=500, content={"detail": "oss_config_incomplete"})
    try:
        import oss2
    except Exception:
        return JSONResponse(status_code=500, content={"detail": "oss2_not_installed"})
    endpoint = settings.oss_endpoint.strip()
    if not endpoint.startswith("http"):
        endpoint = "https://" + endpoint
    auth = oss2.Auth(settings.oss_access_key_id, settings.oss_access_key_secret)
    bucket = oss2.Bucket(auth, endpoint, settings.oss_bucket)
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    signed_url = bucket.sign_url('PUT', key, int(expires or 300), headers=headers)
    public_host = (settings.oss_public_host or "").strip()
    if public_host:
        base = public_host.rstrip('/')
        public_url = f"{base}/{key}"
    else:
        public_url = f"https://{settings.oss_bucket}.{settings.oss_endpoint}/{key}"
    return {
        "method": "PUT",
        "upload_url": signed_url,
        "public_url": public_url,
        "key": key,
        "expires": int(expires or 300)
    }

@router.post("/delete_image")
async def delete_image(payload: dict = Body(...)):

    filename = payload.get("filename")
    if not filename:
        return JSONResponse(status_code=400, content={"error": "filename required"})

    import oss2

    auth = oss2.Auth(settings.oss_access_key_id, settings.oss_access_key_secret)
    bucket = oss2.Bucket(auth, settings.oss_endpoint, settings.oss_bucket)

    try:
        bucket.delete_object(f"{settings.oss_key_prefix}/{filename}")
        return { "success": True }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
