import json
import re

import numpy as np
import httpx
import logging
from app.config import settings  # 导入配置
from app.services.vectorstore import search_texts_with_scores  # 导入带相似度分数的检索函数
from app.services.embedding import get_embedder  # 嵌入模型
from typing import AsyncGenerator, List, Dict, Optional, Any

# 内存会话存储：{session_id: [{"role": "...", "content": "..."}, ...]}
# 每个会话最多保存最近6轮对话（12条消息）
_session_store: Dict[str, List[Dict[str, str]]] = {}
logger = logging.getLogger("rag_aom.rag_chain")
_MAX_SESSIONS: int = 1000
_MAX_EMBED_CACHE_SIZE: int = 5000

def _process_responses_event(obj: Dict,
                             accumulated_text: str,
                             tool_call_args_buffer: Dict[str, str] | None = None,
                             tool_call_name_buffer: Dict[str, str] | None = None,
                             tool_index_to_id: Dict[int, str] | None = None,
                             final_tool_calls: List[Dict] | None = None) -> tuple[str, List[Dict], List[Dict]]:
    out_events: List[Dict] = []
    if not isinstance(obj, dict):
        return accumulated_text, out_events, (final_tool_calls or [])

    t = obj.get("type")
    if t == "response.output_text.delta":
        text = obj.get("delta", "")
        if isinstance(text, str) and text:
            accumulated_text += text
            out_events.append({"type": "chunk", "text": text})
    elif t in ("response.function_call.delta", "response.tool_call.delta") and tool_call_args_buffer is not None and tool_call_name_buffer is not None:
        call_id = obj.get("call_id") or obj.get("id") or "default"
        name = obj.get("name")
        args_seg = obj.get("arguments", "") or obj.get("arguments_delta", "") or obj.get("delta", "")
        if call_id not in tool_call_args_buffer:
            tool_call_args_buffer[call_id] = ""
        if call_id not in tool_call_name_buffer:
            tool_call_name_buffer[call_id] = None
        if name:
            tool_call_name_buffer[call_id] = name
        if isinstance(args_seg, str) and args_seg:
            prev = tool_call_args_buffer[call_id]
            tool_call_args_buffer[call_id] = prev + args_seg
            if prev == "" and (name or tool_call_name_buffer[call_id]) == "image_generation":
                out_events.append({"type": "image_generation.start"})
    elif t == "response.error":
        err = obj.get("error", {})
        msg = err.get("message") or str(err)
        out_events.append({"type": "error", "error": msg})

    return accumulated_text, out_events, (final_tool_calls or [])


def _update_session_history(session_id: str, new_message: Dict[str, str], max_messages: Optional[int] = None):
    """
    更新会话历史，保持最近max_messages条消息
    """
    if session_id not in _session_store:
        _session_store[session_id] = []

    _session_store[session_id].append(new_message)

    # 可选：保持最近max_messages条消息；默认保留完整历史
    if max_messages is not None and len(_session_store[session_id]) > max_messages:
        _session_store[session_id] = _session_store[session_id][-max_messages:]

    # 全局会话数量上限，淘汰最早插入的会话
    if len(_session_store) > _MAX_SESSIONS:
        oldest_key = next(iter(_session_store))
        if oldest_key != session_id:
            _session_store.pop(oldest_key, None)


def _get_session_history(session_id: str) -> List[Dict[str, str]]:
    """
    获取会话历史
    """
    return _session_store.get(session_id, [])


def _clear_session_history(session_id: str) -> None:
    """清空指定会话的历史，但不影响其它会话。"""
    _session_store[session_id] = []


# 全局缓存：{ text -> embedding }
_embedding_cache: Dict[str, List[float]] = {}


def _get_or_compute_embedding(text: str) -> List[float]:
    """获取单条文本的 embedding，带缓存。"""
    if text in _embedding_cache:
        return _embedding_cache[text]
    emb = get_embedder().embed_query(text)
    _embedding_cache[text] = emb
    if len(_embedding_cache) > _MAX_EMBED_CACHE_SIZE:
        oldest_key = next(iter(_embedding_cache))
        if oldest_key != text:
            _embedding_cache.pop(oldest_key, None)
    return emb


def embedding_similarity(query_text: str, texts: List[str]) -> List[float]:
    """
    计算 query 与一批文本的余弦相似度（范围 [-1, 1]）。
    优化点：
      1. 缓存文本 embedding，避免重复计算
      2. 用 numpy 向量化运算，比 Python for 快
    """
    if not texts:
        return []

    query_vec = np.array(_get_or_compute_embedding(query_text), dtype=np.float32).reshape(1, -1)

    # 批量取出历史文本 embedding（缓存里没有的就现算）
    text_vecs = np.array([_get_or_compute_embedding(t) for t in texts], dtype=np.float32)

    # 归一化到单位向量（避免手写余弦公式）
    query_norm = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)
    text_norms = text_vecs / np.linalg.norm(text_vecs, axis=1, keepdims=True)

    # 批量点积 => 相似度
    similarities = np.dot(query_norm, text_norms.T)[0]
    return similarities.tolist()


def _estimate_tokens(text: str) -> int:
    """粗略估算token数量：经验近似，字符数/4。"""
    if not text:
        return 0
    return max(1, len(text) // 4)


def build_prompt(question: str, kb_snippets: List[str]) -> str:  # 定义构建提示词的函数（仅知识库）
    kb_block = "\n".join([f"[Knowledge Base]{i + 1}. {s}" for i, s in enumerate(kb_snippets)])  # 将知识库片段拼接为块
    prompt = (
        "You are an AI content generator for AomDisplay, a marketplace for display products.\n"
        "AOM Displays is a supplier specializing in “trade show / display equipment, custom printing, and exhibit hardware”, providing booths, stands, lightboxes, tents, exhibition displays, fabric printing, design customization, and logistics services.\n"
        "You must follow this rule:\n"
        "- If the user question is related to the display/exhibition industry, trade show equipment, printing, signage, booths, tents, lightboxes, hardware, custom graphics, or any business related to AOM Displays, then you should answer normally.\n"
        "- If the question is NOT related to this industry, you must reply: “Sorry, there is no relevant information available.” (Regardless of what the knowledge base contains.)\n"
        "Your role is to help users:\n"
        "- Recommend suitable products based on their needs\n"
        "- Introduce and explain product features\n"
        "- Answer any product-related questions\n\n"
        "Use only the knowledge base snippets below to answer user questions:\n"
        f"{kb_block}\n\n"
        "Requirements:\n"
        "1. If the knowledge base snippets can answer, please combine the information to respond.\n"
        "2. The answer must be concise, accurate, and actionable. Avoid unnecessary explanations and assumptions.\n"
        "3. Do not fabricate content that does not exist in the knowledge base.\n"
        "4. Do NOT mention any internal IDs, database identifiers, or technical codes.\n"
        "5. If an ID or code appears (e.g., category ID or product ID ), replace it with its readable name or description if available; otherwise, omit it.\n"
        "6. Focus on product recommendation, description, and guidance for AomDisplay users.\n"
        "7. Provide a professional, well-structured description without any conversational elements or prompts for further interaction.\n"
        "8. Do not ask questions or invite further discussion in the response.\n\n"
        f"User Question: {question}\n"
        "Final Answer:"
    )
    return prompt  # 返回提示词


async def generate_followup_questions(
        question: str,
        final_answer: str,
        kb_snippets: List[str],
) -> List[str]:
    """调用模型生成3个逻辑连贯、探索性的后续问题。

    - 输入：原始问题、最终答案、知识库片段
    - 输出：3个建议问题的列表
    - 要求：模型仅以JSON数组形式返回3个中文字符串（每条≤100字，行业相关）
    """
    try:
        kb_block = "\n".join([f"- {s}" for s in kb_snippets[:8]])
        prompt = (
            "You are a suggestion question generator for a RAG system. Please generate questions based on the user's query, the final answer, and relevant knowledge fragments."
            "Directly generate three follow-up questions that are logically coherent, exploratory, and highly relevant to the exhibition/display industry.\n\n"
            "The industry scope includes, but is not limited to: exhibition equipment, custom printing, exhibit hardware, booths/stalls, light boxes, tents, hardware accessories, custom graphics, and AOM Displays-related services.\n"
            "Requirements:\n"
            "1) Each question must be **within 100 characters**.\n"
            "2) Output only the question itself, without numbering or explanations, and avoid repeating the user's original question.\n"
            "3) The questions should cover key knowledge points in the answers and guide further in-depth exploration.\n"
            "4) If the user's question falls outside the industry scope, generate industry-related guiding questions.\n\n"
            f"User question:{question}\n"
            f"Final Answer:{final_answer}\n"
            f"Knowledge Fragment:\n{kb_block}\n\n"
            "Return only a JSON array containing three strings, with no other text output."
        )

        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        url = (settings.openai_base_url.rstrip("/") + "/responses"
               if settings.openai_base_url else "https://api.openai.com/v1/responses")
        payload = {
            "model": settings.chat_model,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                }
            ],
            "stream": False,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, headers=headers, json=payload)
            data = resp.json()

        # 尝试从Responses API通用结构中提取文本
        text_out = ""
        try:
            out_list = data.get("output") or []
            for item in out_list:
                for c in item.get("content", []) or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                        t = c.get("text")
                        if isinstance(t, str) and t.strip():
                            text_out += t
            if not text_out:
                text_out = data.get("output_text") or data.get("text") or ""
        except Exception:
            text_out = data.get("output_text") or data.get("text") or ""

        suggestions: List[str] = []
        try:
            arr = json.loads(text_out)
            if isinstance(arr, list):
                suggestions = [str(x).strip() for x in arr if isinstance(x, str)]
        except Exception:
            # 容错：若模型未严格返回JSON数组，尝试按行分割提取前3条
            lines = [l.strip() for l in (text_out or "").splitlines() if l.strip()]
            suggestions = lines[:3]

        # 只保留前三条非空问题，并控制长度≤100
        cleaned: List[str] = []
        for q in suggestions:
            if isinstance(q, str):
                s = q.strip()
                if s:
                    if len(s) > 100:
                        s = s[:100]
                    cleaned.append(s)
            if len(cleaned) >= 3:
                break
        suggestions = cleaned
        return suggestions
    except Exception as e:
        logger.error(f"generate_followup_questions error: {e}")
        return []


async def answer_with_rag_stream(
        question: str,
        top_k_kb: int,
        *,
        session_id: Optional[str] = None,
        new_topic: bool = False,
        top_n_history: Optional[int] = None,
        history_similarity_threshold: Optional[float] = None,
        topic_similarity_threshold: Optional[float] = None,
        image_urls: Optional[List[str]] = None,
        images_base64: Optional[List[str]] = None,
) -> AsyncGenerator[str, None]:
    """
    流式知识库RAG回答
    使用分层检索功能
    """

    is_safe = await run_moderation(question, image_urls=image_urls)
    if not is_safe:
        yield json.dumps({"type": "done", "answer": "⚠️ The input content violates the usage guidelines and cannot be answered."}) + "\n"
        return

    # 会话上下文：可选历史过滤
    filtered_history: List[Dict[str, str]] = []
    if session_id:
        if new_topic:
            _clear_session_history(session_id)
        session_messages = _get_session_history(session_id)
        message_texts = [m["content"] for m in session_messages]
        similarity_scores = embedding_similarity(question, message_texts) if message_texts else []
        topic_thr = topic_similarity_threshold or settings.topic_similarity_threshold
        is_new_topic_detected = bool(similarity_scores) and max(similarity_scores) < topic_thr

        # 保存用户消息
        _update_session_history(session_id, {"role": "user", "content": question})

        hist_thr = history_similarity_threshold or settings.default_history_similarity_threshold
        hist_top_n = top_n_history or settings.default_top_n_history
        if is_new_topic_detected:
            filtered_history = session_messages[-1:]
        else:
            pairs = list(zip(session_messages, similarity_scores))
            pairs.sort(key=lambda x: x[1], reverse=True)
            filtered_history = [m for (m, s) in pairs if s >= hist_thr][:hist_top_n]

    kb_doc_pairs = search_texts_with_scores(question, top_k=top_k_kb, hierarchical=True)
    kb_snippets = [d.page_content for (d, _) in kb_doc_pairs]
    # 收集KB里的图片URL（如果元数据包含 image_url / image_urls）
    kb_image_urls: List[str] = []
    for (doc, _) in kb_doc_pairs:
        md = getattr(doc, "metadata", None) or {}
        u = md.get("image_url")
        if isinstance(u, str) and u.strip():
            kb_image_urls.append(u.strip())
        us = md.get("image_urls")
        if isinstance(us, list):
            kb_image_urls.extend([x for x in us if isinstance(x, str) and x])
        elif isinstance(us, str):
            kb_image_urls.extend([x.strip() for x in us.split(',') if x.strip()])
    # 去重并限制数量，避免提示过长
    seen = set()
    unique_kb_image_urls: List[str] = []
    for url in kb_image_urls:
        if url not in seen:
            unique_kb_image_urls.append(url)
            seen.add(url)
            if len(unique_kb_image_urls) >= 5:
                break

    prompt_text = build_prompt(question, kb_snippets)
    if filtered_history:
        history_block = "\n".join(f"[{m['role']}] {m['content']}" for m in filtered_history)
        prompt_text = f"Conversation history:\n{history_block}\n\n" + prompt_text


    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json"
    }

    accumulated_text = ""

    async with httpx.AsyncClient(timeout=120) as client:
        url = (settings.openai_base_url.rstrip("/") + "/responses"
               if settings.openai_base_url else "https://api.openai.com/v1/responses")
        logger.warning(f"[RAW url] {url}")

        content_items: List[Dict] = [{"type": "input_text", "text": prompt_text}]
        for url_item in (image_urls or [])[:8]:
            if isinstance(url_item, str) and url_item.strip():
                content_items.append({"type": "input_image", "image_url": url_item.strip()})
        for b64 in (images_base64 or [])[:8]:
            if isinstance(b64, str) and b64.strip():
                data_uri = b64 if b64.strip().startswith("data:image") else f"data:image/png;base64,{b64.strip()}"
                content_items.append({"type": "input_image", "image_url": data_uri})
        # for url in unique_kb_image_urls:
        #     content_items.append({"type": "input_image", "image_url": url})
        tools = [{"type": "image_generation"}]

        payload = {
            "model": settings.chat_model,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": content_items,
                }
            ],
            "tools": tools,
            "stream": True,
        }

        tool_call_args_buffer: Dict[str, str] = {}
        tool_call_name_buffer: Dict[str, str] = {}
        tool_index_to_id: Dict[int, str] = {}
        final_tool_calls: List[Dict] = []
        image_b64_acc: str = ""
        image_started: bool = False

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            async for line in response.aiter_lines():
                logger.warning(f"[RAW STREAM] {line}")
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    logger.info(f"responses event: {data_str}")
                    obj = json.loads(data_str)
                    accumulated_text, events, final_tool_calls = _process_responses_event(
                        obj,
                        accumulated_text,
                        tool_call_args_buffer,
                        tool_call_name_buffer,
                        tool_index_to_id,
                        final_tool_calls
                    )
                    # 简单处理图片输出事件：将 base64 聚合为 data URL
                    t = obj.get("type")
                    if t == "response.output_image.delta":
                        delta = obj.get("delta") or obj.get("b64") or ""
                        if isinstance(delta, str) and delta:
                            image_b64_acc += delta
                            if not image_started:
                                image_started = True
                                yield json.dumps({"type": "image_generation.start"}) + "\n"
                    for ev in events:
                        if ev.get("type") == "chunk":
                            yield json.dumps(ev) + "\n"
                except Exception as e:
                    logger.error(f"ask stream parse error: {e}")
                    continue

    if session_id:
        _update_session_history(session_id, {"role": "assistant", "content": accumulated_text})

    # 如果流中聚合到了图片数据，输出 data URL
    if image_b64_acc:
        try:
            yield json.dumps({
                "type": "image_generation.completed",
                "url": f"data:image/png;base64,{image_b64_acc}",
                "output_format": "png"
            }) + "\n"
        except Exception as e:
            logger.error(f"image aggregation error: {e}")
            yield json.dumps({"type": "image_generation.error", "error": str(e)}) + "\n"

    # 生成并输出建议问题（在最终done之前）
    try:
        suggestions = await generate_followup_questions(question, accumulated_text, kb_snippets)
        if suggestions:
            yield json.dumps({"type": "suggestions", "questions": suggestions}) + "\n"
    except Exception as e:
        logger.error(f"suggestions generation error: {e}")

    yield json.dumps({"type": "done", "answer": accumulated_text}) + "\n"

# 调用 moderation api 审核内容
async def run_moderation(text: str, image_urls: Optional[List[str]] = None) -> bool:
    url = (settings.openai_base_url.rstrip("/") + "/moderation"
           if settings.openai_base_url else "https://api.openai.com/v1/moderation")
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json"
    }
    inputs: List[Dict[str, Dict]] = [{"type": "text", "text": text}]
    for u in (image_urls or [])[:8]:
        if isinstance(u, str) and u.strip():
            inputs.append({"type": "image_url", "image_url": {"url": u.strip()}})
    payload = {"model": "omni-moderation-latest", "input": inputs}
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            resp = await client.post(url, headers=headers, json=payload)
            logger.warning(
                "[MODERATION][RAW RESPONSE] status=%s body=%s",
                resp.status_code, resp.text
            )
            if resp.status_code >= 400:
                return True
            data = resp.json()
        except Exception as e:
            logger.error(f"moderation request error: {e}")
            return True
    flagged = False
    try:
        results = data.get("results")
        if isinstance(results, list) and results:
            flagged = bool(results[0].get("flagged", False))
        elif "flagged" in data:
            flagged = bool(data.get("flagged", False))
        else:
            flagged = False
    except Exception as e:
        logger.error(f"moderation parse error: {e}")
        flagged = False
    logger.warning(
        "[MODERATION][FINAL] flagged=%s → return=%s",
        flagged, (not flagged)
    )
    return not flagged
