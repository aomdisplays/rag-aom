import os  # 导入os模块用于目录操作
import logging
from typing import List, Optional  # 导入类型标注所需类型
from langchain_chroma import Chroma  # 导入Chroma向量库适配器
from langchain.docstore.document import Document  # 导入Document类型用于封装文本及元数据
from app.config import settings  # 导入全局配置settings
from app.services.embedding import get_embedder  # 导入嵌入模型获取函数


_vectorstore: Optional[Chroma] = None  # 定义模块级缓存变量用于保存向量库对象
logger = logging.getLogger("rag_aom.vectorstore")
_chunk_query_cache: dict[str, list[tuple[str, dict]]] = {}
_CHUNK_CACHE_LIMIT: int = 200


def _ensure_persist_dir() -> None:  # 定义私有函数确保持久化目录存在
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)  # 若目录不存在则创建


def get_vectorstore() -> Chroma:  # 定义公开函数获取向量库对象
    global _vectorstore  # 使用模块级全局变量
    if _vectorstore is None:  # 如果尚未创建向量库实例
        _ensure_persist_dir()  # 确保持久化目录存在
        _vectorstore = Chroma(  # 创建Chroma向量库实例
            collection_name="kb_store",  # 指定集合名称为kb
            embedding_function=get_embedder(),  # 指定嵌入函数
            persist_directory=settings.chroma_persist_dir,  # 指定持久化目录
        )  # 结束实例化
    return _vectorstore  # 返回向量库对象


def _filter_metadata(metadata: dict) -> dict:
    """过滤元数据，确保所有值都是 ChromaDB 支持的基本类型"""
    # 首先将列表转换为逗号分隔的字符串
    filtered = {}
    for key, value in metadata.items():
        if isinstance(value, list):
            # 将列表转换为逗号分隔的字符串
            filtered[key] = ",".join(map(str, value))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            filtered[key] = value
        else:
            # 其他类型尝试转换为字符串
            try:
                filtered[key] = str(value)
            except:
                # 如果转换失败，跳过该字段
                continue
    return filtered


def add_texts(texts: str) -> int:  # 定义将文本列表写入向量库的函数
    if not texts:  # 如果传入的列表为空
        return 0  # 直接返回0表示没有新增
    vectorstore = get_vectorstore()  # 获取向量库对象
    document = Document(page_content=texts, metadata={"source": "manual","file_name": "manual"})

    # 过滤复杂元数据
    serializable_doc = Document(
        page_content=document.page_content,
        metadata=_filter_metadata(document.metadata)
    )

    # 添加到向量库
    vectorstore.add_documents([serializable_doc])

    # 持久化（兼容旧版本）
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    return 1  # 成功添加1条


def search_texts_with_scores(query: str, top_k: int = 5, hierarchical: bool = True):  # 返回(文档, 分数)
    vectorstore = get_vectorstore()
    try:
        # 增加检索数量，以便后续分层过滤
        search_k = top_k * 2 if hierarchical else top_k
        raw_pairs = vectorstore.similarity_search_with_relevance_scores(query, k=search_k)
    except Exception:
        # 兼容旧版本：没有分数接口则退化为None分数
        search_k = top_k * 2 if hierarchical else top_k
        docs = vectorstore.similarity_search(query, k=search_k)
        raw_pairs = [(d, None) for d in docs]

    # 将可能的余弦相似度 [-1,1] 归一化到 [0,1]，并裁剪边界
    def normalize(score: float | None) -> float | None:
        if score is None:
            return None
        try:
            s = float(score)
        except Exception:
            return None

        # 确保所有分数都在0到1之间
        # 如果是余弦相似度 [-1,1]，归一化到 [0,1]
        if -1.0 <= s <= 1.0:
            s = (s + 1.0) / 2.0
        # 将任何异常值裁剪到 [0,1]
        return max(0.0, min(1.0, s))

    normalized_pairs = [(d, normalize(s)) for (d, s) in raw_pairs]

    # 按内容去重，保持顺序
    seen_contents: set[str] = set()
    deduped: list[tuple[Document, float | None]] = []
    for doc, sc in normalized_pairs:
        content = doc.page_content
        if content in seen_contents:
            continue
        seen_contents.add(content)
        deduped.append((doc, sc))

    # 应用相似度阈值过滤
    threshold = settings.kb_similarity_threshold
    filtered_pairs = []
    for doc, score in deduped:
        if score is None or score >= threshold:
            filtered_pairs.append((doc, score))

    # 如果不需要分层检索，直接合并分块并返回结果
    if not hierarchical:
        merged_pairs = _merge_document_chunks_with_priority(filtered_pairs, vectorstore)
        return merged_pairs[:top_k]

    # 分层检索逻辑
    # 1. 按文档类型分组
    product_docs = []
    category_docs = []
    faq_docs = []
    other_docs = []

    for doc, score in filtered_pairs:
        doc_type = doc.metadata.get("doc_type", "other")
        if doc_type == "product":
            product_docs.append((doc, score))
        elif doc_type == "category":
            category_docs.append((doc, score))
        elif doc_type == "faq":
            faq_docs.append((doc, score))
        else:
            other_docs.append((doc, score))

    # 2. 创建ID到文档的映射
    product_id_map = {}
    for doc, _ in product_docs:
        product_id = doc.metadata.get("product_id")
        if product_id:
            product_id_map[product_id] = doc

    category_id_map = {}
    for doc, _ in category_docs:
        category_id = doc.metadata.get("category_id")
        if category_id:
            category_id_map[category_id] = doc

    # 3. 收集相关的分类和产品ID
    related_category_ids = set()
    related_product_ids = set()

    # 从产品文档中收集分类ID
    for doc, _ in product_docs:
        # 处理单个分类ID
        category_id = doc.metadata.get("category_id")
        if category_id:
            related_category_ids.add(category_id)

        # 处理多个分类ID
        category_ids = doc.metadata.get("category_ids", "")
        if category_ids:
            for cid in category_ids.split(','):
                if cid.strip():
                    related_category_ids.add(cid.strip())

    # 从FAQ文档中收集产品ID和分类ID
    for doc, _ in faq_docs:
        # 处理产品ID
        product_ids = doc.metadata.get("product_ids", "")
        if product_ids:
            for pid in product_ids.split(','):
                if pid.strip():
                    related_product_ids.add(pid.strip())

        # 处理分类ID
        category_ids = doc.metadata.get("category_ids", "")
        if category_ids:
            for cid in category_ids.split(','):
                if cid.strip():
                    related_category_ids.add(cid.strip())

    # 4. 按优先级组合结果
    result_pairs = []

    # 首先添加FAQ文档（如果有）
    result_pairs.extend(faq_docs[:max(1, top_k // 4)])

    # 然后添加产品文档
    result_pairs.extend(product_docs[:max(1, top_k // 2)])

    # 添加相关的分类文档
    related_category_docs = []
    for doc, score in category_docs:
        category_id = doc.metadata.get("category_id")
        if category_id and category_id in related_category_ids:
            related_category_docs.append((doc, score))

    result_pairs.extend(related_category_docs[:max(1, top_k // 4)])

    # 如果结果不足，添加其他分类文档
    if len(result_pairs) < top_k:
        remaining_category_docs = [pair for pair in category_docs if pair not in related_category_docs]
        result_pairs.extend(remaining_category_docs[:top_k - len(result_pairs)])

    # 如果结果仍不足，添加其他文档
    if len(result_pairs) < top_k:
        result_pairs.extend(other_docs[:top_k - len(result_pairs)])

    # 5. 添加关联信息到文档元数据
    for doc, score in result_pairs:
        metadata = doc.metadata
        doc_type = metadata.get("doc_type")

        if doc_type == "product":
            # 添加关联的分类信息
            category_id = metadata.get("category_id")
            if category_id and category_id in category_id_map:
                category_doc = category_id_map[category_id]
                metadata["category_path"] = category_doc.metadata.get("category_path", "")

            # 添加关联的产品信息（自身）
            product_name = metadata.get("product_name")
            if product_name:
                metadata["related_product_names"] = [product_name]

        elif doc_type == "faq":
            # 添加关联的产品信息
            product_ids = metadata.get("product_ids", "")
            if product_ids:
                related_product_names = []
                for pid in product_ids.split(','):
                    pid = pid.strip()
                    if pid and pid in product_id_map:
                        product_doc = product_id_map[pid]
                        product_name = product_doc.metadata.get("product_name", "")
                        if product_name:
                            related_product_names.append(product_name)

                if related_product_names:
                    metadata["related_product_names"] = related_product_names

            # 添加关联的分类信息
            category_ids = metadata.get("category_ids", "")
            if category_ids:
                category_paths = []
                for cid in category_ids.split(','):
                    cid = cid.strip()
                    if cid and cid in category_id_map:
                        category_doc = category_id_map[cid]
                        category_path = category_doc.metadata.get("category_path", "")
                        if category_path:
                            category_paths.append(category_path)

                if category_paths:
                    metadata["category_path"] = " > ".join(category_paths)

    # 合并同一文档的多个分块
    result_pairs = _merge_document_chunks_with_priority(result_pairs, vectorstore)
    
    # 按相关性重新排序
    result_pairs.sort(key=lambda x: x[1] if x[1] is not None else 0, reverse=True)

    return result_pairs[:top_k]


def add_documents(documents: List[Document]) -> int:
    """
    将文档批量写入向量库（自动分批，防止超过 Chroma 最大批次限制）
    """
    if not documents:
        return 0

    vectorstore = get_vectorstore()

    # 过滤不可序列化的元数据
    serializable_docs = [
        Document(page_content=d.page_content, metadata=_filter_metadata(d.metadata))
        for d in documents
    ]

    # 分批写入配置
    max_batch_size = 5000
    total_docs = len(serializable_docs)
    num_batches = (total_docs + max_batch_size - 1) // max_batch_size

    logger.info(f"Start adding {total_docs} documents in {num_batches} batches")

    added_count = 0

    # 分批写入 Chroma，防止 InternalError
    for i in range(0, total_docs, max_batch_size):
        batch = serializable_docs[i:i + max_batch_size]
        logger.info(f"Adding batch {i // max_batch_size + 1}/{num_batches} size={len(batch)}")
        vectorstore.add_documents(batch)
        added_count += len(batch)

    # 持久化保存
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()
        logger.info("VectorStore persisted successfully")

    logger.info(f"Added {added_count} documents successfully")
    return added_count


def list_kb_items_grouped(page: int = 1, page_size: int = 20, file_name: Optional[str] = None) -> dict:
    """分页列出知识库文档，按文件/来源分组，返回 {total, page, page_size, items[]}"""
    vectorstore = get_vectorstore()
    # 访问底层 Chroma collection 以执行查询
    try:
        collection = vectorstore._collection  # type: ignore[attr-defined]
    except Exception as e:
        raise RuntimeError(f"Chroma collection not accessible: {e}")

    # 构建查询条件
    where = {"file_name": file_name} if file_name else None

    # 获取所有符合条件的文档
    result = collection.get(
        where=where,
        include=["documents", "metadatas"],  # 移除 ids
    )
    docs = result.get("documents", [])
    metas = result.get("metadatas", [])
    ids = result.get("ids", [])

    groups = {}
    for i, content in enumerate(docs):
        metadata = metas[i] if i < len(metas) else {}
        doc_id = ids[i] if i < len(ids) else str(i)  # 用 metadata 中的 id 或索引作为 fallback

        group_key = metadata.get("file_name", metadata.get("source", "未知来源"))
        if group_key not in groups:
            groups[group_key] = {"source": group_key, "count": 0, "chunks": []}

        groups[group_key]["count"] += 1

    # 转换为列表并排序（按文件名/来源名称）
    grouped_items = list(groups.values())
    grouped_items.sort(key=lambda x: x["source"])
    
    # 计算总分组数
    total_groups = len(grouped_items)
    
    # 分页处理
    page = max(1, int(page))
    page_size = max(1, int(page_size))
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    
    # 返回当前页的分组
    paged_items = grouped_items[start_idx:end_idx] if start_idx < total_groups else []
    
    return {
        "total": total_groups,
        "page": page,
        "page_size": page_size,
        "items": paged_items
    }


def get_kb_item_chunks(source: str, page: int = 1, page_size: int = 20) -> dict:
    """获取指定来源/文件的分块，支持分页查询"""
    vectorstore = get_vectorstore()
    try:
        collection = vectorstore._collection  # type: ignore[attr-defined]
    except Exception as e:
        raise RuntimeError(f"Chroma collection not accessible: {e}")
    
    # 构建查询条件：优先按file_name查询，如果没有结果再按source查询
    where_file = {"file_name": source}
    where_source = {"source": source}

    # 先尝试按 file_name 查询
    result = collection.get(
        where=where_file,
        include=["documents", "metadatas"],  # 移除 ids
    )

    docs = result.get("documents", [])
    metas = result.get("metadatas", [])
    ids = result.get("ids", [])

    # 如果没有结果，再尝试按 source 查询
    if not docs:
        result = collection.get(
            where=where_source,
            include=["documents", "metadatas"],  # 移除 ids
        )
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        ids = result.get("ids", [])

    # 构建所有分块
    all_chunks = []
    for i, content in enumerate(docs):
        metadata = metas[i] if i < len(metas) else {}
        doc_id = ids[i] if i < len(ids) else str(i)
        all_chunks.append({
            "id": doc_id,
            "content": content,
            "metadata": metadata
        })

    # 计算分页
    total_chunks = len(all_chunks)
    page = max(1, int(page))
    page_size = max(1, int(page_size))
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    
    # 获取当前页的分块
    paged_chunks = all_chunks[start_idx:end_idx] if start_idx < total_chunks else []
    
    return {
        "source": source,
        "total": total_chunks,
        "page": page,
        "page_size": page_size,
        "chunks": paged_chunks
    }


def delete_kb_items(ids: Optional[List[str]] = None, file_names: Optional[List[str]] = None) -> int:
    """删除指定文档或整文件，返回估算删除数量。优先按ids删除，其次按file_name删除。"""
    vectorstore = get_vectorstore()
    total_deleted = 0

    # 先删除指定 ids
    if ids:
        total_deleted += len(ids)
        try:
            vectorstore.delete(ids=ids)
        except Exception as e:
            logger.error(f"Delete by ids failed: {e}")

    # 再按文件名列表删除
    if file_names:
        for file_name in file_names:
            filt = {"file_name": file_name}
            try:
                # 先获取待删数量
                collection = vectorstore._collection  # type: ignore[attr-defined]
                got = collection.get(where=filt, include=["documents"])
                count = len(got.get("ids", []))
                total_deleted += count

                # 执行删除
                vectorstore.delete(where=filt)
            except Exception as e:
                logger.error(f"Delete by file_name '{file_name}' failed: {e}")

    # 尝试持久化
    if hasattr(vectorstore, "persist"):
        try:
            vectorstore.persist()
        except Exception:
            logger.warning("Persist after delete failed")

    return total_deleted


def _merge_document_chunks_with_priority(doc_pairs: List[tuple[Document, float | None]], vectorstore: Chroma) -> List[tuple[Document, float | None]]:
    """
    优先级合并文档分块：
    1. 按分数排序，优先处理高分分块
    2. 对于高分分块，查找其完整文档的所有分块
    3. 如果缺失分块，从向量库中查询获取
    4. 合并完整文档后再处理剩余分块
    """
    if not doc_pairs:
        return []
    
    # 按分数排序，优先处理高分分块
    sorted_pairs = sorted(doc_pairs, key=lambda x: x[1] if x[1] is not None else 0, reverse=True)
    
    processed_docs = set()  # 已处理的文档标识符
    merged_results = []
    
    # 第一阶段：处理高分分块，确保获得完整文档
    for doc, score in sorted_pairs:
        metadata = doc.metadata
        file_name = metadata.get("file_name", "")
        row = metadata.get("row", 0)
        doc_type = metadata.get("doc_type", "")
        
        # 创建文档标识符
        doc_key = f"{file_name}_{row}_{doc_type}"
        
        if doc_key in processed_docs:
            continue
            
        processed_docs.add(doc_key)
        
        # 检查是否有分块信息
        chunk_index = metadata.get("chunk_index")
        total_chunks = metadata.get("total_chunks")
        
        if chunk_index is None or total_chunks is None or total_chunks <= 1:
            # 没有分块信息或只有一个分块，直接添加
            merged_results.append((doc, score))
            continue
        
        # 收集当前文档的所有分块
        current_doc_chunks = []
        
        # 从已有的doc_pairs中查找同一文档的其他分块
        for other_doc, other_score in doc_pairs:
            other_metadata = other_doc.metadata
            other_file_name = other_metadata.get("file_name", "")
            other_row = other_metadata.get("row", 0)
            other_doc_type = other_metadata.get("doc_type", "")
            other_doc_key = f"{other_file_name}_{other_row}_{other_doc_type}"
            
            if other_doc_key == doc_key:
                current_doc_chunks.append((other_doc, other_score))
        
        # 检查是否缺失分块
        existing_chunk_indices = set()
        for chunk_doc, _ in current_doc_chunks:
            chunk_idx = chunk_doc.metadata.get("chunk_index")
            if chunk_idx is not None:
                existing_chunk_indices.add(chunk_idx)
        
        expected_indices = set(range(total_chunks))
        missing_indices = expected_indices - existing_chunk_indices
        
        # 如果有缺失的分块，从向量库中查询
        if missing_indices:
            try:
                collection = vectorstore._collection

                # 优先使用主键查询（product/category/faq/article），否则退化为按 file_name 查询
                id_where = None
                if doc_type == "product":
                    pid = metadata.get("product_id")
                    if not pid:
                        pids = metadata.get("product_ids")
                        if isinstance(pids, list) and pids:
                            pid = str(pids[0])
                        elif isinstance(pids, str) and pids.strip():
                            pid = pids.split(',')[0].strip()
                    if pid:
                        id_where = {"product_ids": str(pid)}
                elif doc_type == "category":
                    cid = metadata.get("category_id")
                    if not cid:
                        cids = metadata.get("category_ids")
                        if isinstance(cids, list) and cids:
                            cid = str(cids[0])
                        elif isinstance(cids, str) and cids.strip():
                            cid = cids.split(',')[0].strip()
                    if cid:
                        id_where = {"category_ids": str(cid)}
                elif doc_type == "faq":
                    fid = metadata.get("faq_id")
                    if fid:
                        id_where = {"faq_id": str(fid)}
                elif doc_type == "article":
                    aid = metadata.get("article_id")
                    if aid:
                        id_where = {"article_id": str(aid)}

                query_where = id_where if id_where else {"file_name": file_name}

                cache_key = doc_key
                if cache_key not in _chunk_query_cache:
                    result = collection.get(
                        where=query_where,
                        include=["documents", "metadatas"]
                    )
                    docs = result.get("documents", [])
                    metas = result.get("metadatas", [])
                    _chunk_query_cache[cache_key] = [(docs[i], metas[i] if i < len(metas) else {}) for i in range(len(docs))]
                    if len(_chunk_query_cache) > _CHUNK_CACHE_LIMIT:
                        _chunk_query_cache.pop(next(iter(_chunk_query_cache)))

                for content, chunk_metadata in _chunk_query_cache.get(cache_key, []):
                    if chunk_metadata.get("doc_type") != doc_type:
                        continue
                    if row != 0 and chunk_metadata.get("row", 0) != row:
                        continue
                    chunk_idx = chunk_metadata.get("chunk_index")
                    if chunk_idx in missing_indices:
                        missing_doc = Document(page_content=content, metadata=chunk_metadata)
                        missing_score = score * 0.8 if score is not None else None
                        current_doc_chunks.append((missing_doc, missing_score))

            except Exception as e:
                logger.warning(f"Failed to query missing chunks for {doc_key}: {e}")
        
        # 合并当前文档的所有分块
        if len(current_doc_chunks) == 1:
            merged_results.extend(current_doc_chunks)
        else:
            # 按chunk_index排序
            current_doc_chunks.sort(key=lambda x: x[0].metadata.get("chunk_index", 0))
            
            # 合并内容
            merged_content = ""
            merged_metadata = current_doc_chunks[0][0].metadata.copy()
            best_score = None
            
            for chunk_doc, chunk_score in current_doc_chunks:
                merged_content += chunk_doc.page_content
                if chunk_doc.page_content and not merged_content.endswith(" "):
                    merged_content += " "  # 在分块之间添加空格
                    
                # 保留最好的分数
                if best_score is None or (chunk_score is not None and (best_score is None or chunk_score > best_score)):
                    best_score = chunk_score
            
            # 清理合并后的内容
            merged_content = merged_content.strip()
            
            # 更新metadata，移除分块相关信息
            merged_metadata.pop("chunk_index", None)
            merged_metadata.pop("total_chunks", None)
            
            # 创建合并后的文档
            merged_doc = Document(
                page_content=merged_content,
                metadata=merged_metadata
            )
            
            merged_results.append((merged_doc, best_score))
    return merged_results
