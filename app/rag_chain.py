import json

import numpy as np
from langchain_openai import ChatOpenAI  # 导入OpenAI对话模型适配器
import httpx  # 导入httpx以便为ChatOpenAI提供代理
from langchain.prompts import ChatPromptTemplate  # 导入提示模板
from app.config import settings  # 导入配置
from app.services.vectorstore import search_texts_with_scores  # 导入带相似度分数的检索函数
from app.services.embedding import get_embedder  # 嵌入模型
from typing import AsyncGenerator, List, Dict, Optional

# 内存会话存储：{session_id: [{"role": "...", "content": "..."}, ...]}
# 每个会话最多保存最近6轮对话（12条消息）
_session_store: Dict[str, List[Dict[str, str]]] = {}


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
        "You are an AI content generator for AomDisplay,, a marketplace for display products.\n"
        "Please strictly answer the user’s question based on the following knowledge base snippets:\n"
        "Your role is to help users:\n"
        "- Recommend suitable products based on their needs\n"
        "- Introduce and explain product features\n"
        "- Answer any product-related questions\n\n"
        "Use only the knowledge base snippets below to answer user questions:\n"
        f"{kb_block}\n\n"
        "Requirements:\n"
        "1. If the knowledge base snippets can answer, please combine the information to respond.\n"
        "2. If the snippets are insufficient, directly reply: 'Sorry, there is no relevant information available.'\n"
        "3. The answer must be concise, accurate, and actionable. Avoid unnecessary explanations and assumptions.\n"
        "4. Do not fabricate content that does not exist in the knowledge base.\n"
        "5. Do NOT mention any internal IDs, database identifiers, or technical codes.\n"
        "6. If an ID or code appears (e.g., category ID or product ID ), replace it with its readable name or description if available; otherwise, omit it.\n"
        "7. Focus on product recommendation, description, and guidance for AomDisplay users.\n"
        "8. Provide a professional, well-structured description without any conversational elements or prompts for further interaction.\n"
        "9. Do not ask questions or invite further discussion in the response.\n\n"
        f"User Question: {question}\n"
        "Final Answer:"
    )
    return prompt  # 返回提示词


def run_llm(prompt_text: str, temperature: float = 0) -> str:
    """
    调用 LLM，传入 prompt_text，返回回答文本。
    自动处理 proxy、base_url、http_client。
    """
    http_client = None
    if settings.proxy_url:
        try:
            http_client = httpx.Client(proxy=settings.proxy_url, timeout=60)  # 新版 httpx
        except TypeError:
            http_client = httpx.Client(proxies=settings.proxy_url, timeout=60)  # 旧版

    llm_kwargs = {
        "model": settings.chat_model,
        "api_key": settings.openai_api_key,
        "temperature": temperature,
        "http_client": http_client,
    }
    if settings.openai_base_url:
        llm_kwargs["base_url"] = settings.openai_base_url

    llm = ChatOpenAI(**llm_kwargs)  # 构建 LLM
    prompt = ChatPromptTemplate.from_messages([("system", prompt_text)])  # 构建提示模板
    messages = prompt.format_messages()  # 渲染消息
    response = llm.invoke(messages)  # 调用模型生成回答

    # ✅ 打印 token 统计（OpenAI 格式）
    metadata = getattr(response, "response_metadata", {})
    usage = metadata.get("token_usage", {})

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens = usage.get("total_tokens", 0)

    print(f"\n🔹 Token usage summary:")
    print(f"  Prompt tokens:     {prompt_tokens}")
    print(f"  Completion tokens: {completion_tokens}")
    print(f"  Total tokens:      {total_tokens}\n")

    return response.content  # 返回纯文本


async def answer_with_rag_stream(question: str, top_k_kb: int) -> AsyncGenerator[str, None]:
    """
    流式知识库RAG回答（不依赖历史上下文）
    使用分层检索功能
    """
    kb_doc_pairs = search_texts_with_scores(question, top_k=top_k_kb, hierarchical=True)
    kb_snippets = [d.page_content for (d, _) in kb_doc_pairs]

    prompt_text = build_prompt(question, kb_snippets)

    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json"
    }

    proxy = settings.proxy_url.strip() if settings.proxy_url else None
    if proxy and not proxy.startswith(("http://", "https://", "socks5://")):
        proxy = None

    accumulated_text = ""

    async with httpx.AsyncClient(proxy=proxy, timeout=120) as client:
        url = (settings.openai_base_url.rstrip("/") + "/v1/chat/completions"
               if settings.openai_base_url else "https://api.openai.com/v1/chat/completions")

        payload = {
            "model": settings.chat_model,
            "messages": [{"role": "system", "content": prompt_text},{"role": "user", "content": question}],
            "stream": True,
        }

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk_data = json.loads(data_str)
                    delta = chunk_data["choices"][0]["delta"]
                    if "content" in delta:
                        text = delta["content"]
                        accumulated_text += text
                        yield json.dumps({"type": "chunk", "text": text}) + "\n"
                except Exception:
                    continue

    # 完整答案
    yield json.dumps({"type": "done", "answer": accumulated_text}) + "\n"

async def answer_with_chat_rag_stream(
        session_id: str,
        user_message: str,
        top_k_kb: int,
        *,
        new_topic: bool = False,
        top_n_history: Optional[int] = None,
        history_similarity_threshold: Optional[float] = None,
        topic_similarity_threshold: Optional[float] = None,
        max_input_tokens: Optional[int] = None,
) -> AsyncGenerator[str, None]:
    """
    ✅ 流式RAG聊天函数（async generator）
    完全自定义client，不依赖LangChain。
    """

    # 0️⃣ 新话题：清空历史
    if new_topic:
        _clear_session_history(session_id)

    # 1️⃣ 获取会话历史
    session_messages = _get_session_history(session_id)

    # 2️⃣ 历史相似度
    message_texts = [m["content"] for m in session_messages]
    similarity_scores = embedding_similarity(user_message, message_texts) if message_texts else []

    topic_thr = topic_similarity_threshold or settings.topic_similarity_threshold
    is_new_topic_detected = bool(similarity_scores) and max(similarity_scores) < topic_thr

    # 3️⃣ 保存用户输入
    _update_session_history(session_id, {"role": "user", "content": user_message})

    # 4️⃣ 过滤历史
    hist_thr = history_similarity_threshold or settings.default_history_similarity_threshold
    hist_top_n = top_n_history or settings.default_top_n_history

    if is_new_topic_detected:
        filtered_history = session_messages[-1:]
    else:
        pairs = list(zip(session_messages, similarity_scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        filtered_history = [m for (m, s) in pairs if s >= hist_thr][:hist_top_n]

    # 5️⃣ 知识库检索
    kb_doc_pairs = search_texts_with_scores(user_message, top_k=top_k_kb)
    kb_snippets: List[str] = [d.page_content for (d, _) in kb_doc_pairs]

    # 6️⃣ 构建 prompt
    system_preamble = (
        "You are a professional and rigorous intelligent customer service assistant.\n"
        "Please answer the user’s latest question by combining the dialogue history context and the knowledge base snippets:\n\n"
    )
    requirement_block = (
        "Requirements:\n"
        "1. First, directly answer the user's specific question with a clear YES/NO or specific guidance.\n"
        "2. Then provide relevant supporting details from the knowledge base.\n"
        "3. Focus on what the user is specifically asking about.\n"
        "4. Keep the answer concise and actionable.\n"
        "5. If no relevant information exists, reply: 'Sorry, there is no relevant information available.'\n\n"
        "Final Answer:"
    )

    history_block = "\n".join(f"[{m['role']}] {m['content']}" for m in filtered_history)
    kb_block = "\n".join(f"[Knowledge Base]{i + 1}. {s}" for i, s in enumerate(kb_snippets))
    prompt_text = system_preamble + f"User Question:\n{user_message}\n\n" \
                  + f"Conversation history:\n{history_block}\n\n" \
                  + f"Knowledge base snippets:\n{kb_block}\n\n" \
                  + requirement_block

    # 7️⃣ token预算裁剪
    max_tokens_budget = max_input_tokens or settings.chat_max_input_tokens
    margin = settings.token_margin
    if _estimate_tokens(prompt_text) > (max_tokens_budget - margin):
        # 简化历史/KB以符合token预算
        prompt_text = prompt_text[-(max_tokens_budget - margin) * 4:]  # 简单截断

    # 8️⃣ 自定义 httpx client 流式调用 OpenAI Chat Completions
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json"
    }
    accumulated_text = ""
    proxy = settings.proxy_url.strip() if settings.proxy_url else None
    if proxy and not proxy.startswith(("http://", "https://", "socks5://")):
        proxy = None
    async with httpx.AsyncClient(proxy=proxy, timeout=120) as client:
        url = (settings.openai_base_url.rstrip("/") + "/v1/chat/completions"
               if settings.openai_base_url else "https://api.openai.com/v1/chat/completions")

        payload = {
            "model": settings.chat_model,
            "messages": [{"role": "system", "content": prompt_text}],
            "stream": True,
        }

        async with client.stream("POST", url, headers=headers, json=payload) as response:

            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[len("data: "):].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                        delta = chunk_data["choices"][0]["delta"]
                        # 累加内容
                        if "content" in delta:
                            text = delta["content"]
                            accumulated_text += text
                            yield json.dumps({"type": "chunk", "text": text}) + "\n"
                    except Exception:
                        continue

    # 收尾操作放在 with 块之后，确保 httpx 流已完全关闭
    _update_session_history(session_id, {"role": "assistant", "content": accumulated_text})
    yield json.dumps({"type": "done", "answer": accumulated_text}) + "\n"