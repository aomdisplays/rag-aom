from fastapi import APIRouter, Query, UploadFile, File, Path
from typing import List
from app.schemas import (
    KbDeleteRequest, KbDeleteResponse, IngestResponse, IngestRequest,
    KbGroupedListResponse, KbChunksResponse
)
from app.services.file_loader import load_file_bytes, split_documents
from app.services.vectorstore import (
    delete_kb_items, add_texts, add_documents,
    list_kb_items_grouped, get_kb_item_chunks
)

router = APIRouter(prefix="/kb", tags=["knowledge-base"])  # 管理知识库接口


@router.get("/", response_model=KbGroupedListResponse)
async def kb_list(
        page: int = Query(1, ge=1, description="页码，从1开始"),
        page_size: int = Query(20, ge=1, le=200, description="每页大小，默认20，最大200"),
        file_name: str | None = Query(None, description="按文件名过滤"),
) -> KbGroupedListResponse:
    data = list_kb_items_grouped(page=page, page_size=page_size, file_name=file_name)
    return KbGroupedListResponse(**data)


@router.get("/chunks/{source}", response_model=KbChunksResponse)
async def kb_chunks(
        source: str = Path(..., description="文件名或来源"),
        page: int = Query(1, ge=1, description="页码，从1开始"),
        page_size: int = Query(20, ge=1, le=200, description="每页大小，默认20，最大200"),
) -> KbChunksResponse:
    data = get_kb_item_chunks(source, page=page, page_size=page_size)
    return KbChunksResponse(**data)

@router.post("/delete", response_model=KbDeleteResponse)
async def kb_delete(body: KbDeleteRequest) -> KbDeleteResponse:
    deleted = delete_kb_items(ids=body.ids, file_names=body.file_names)
    return KbDeleteResponse(deleted=deleted)

@router.post("/ingest/texts", response_model=IngestResponse)  # 定义POST接口：/ingest/texts
async def ingest_texts(body: IngestRequest) -> IngestResponse:  # 定义处理函数
    added = add_texts(body.texts)  # 调用写入函数将文本入库
    return IngestResponse(added=added)  # 返回响应对象


@router.post("/ingest/files", response_model=IngestResponse)  # 定义POST接口：/ingest/files
async def ingest_files(files: List[UploadFile] = File(...)) -> IngestResponse:  # 定义多文件上传处理
    all_docs = []  # 初始化所有解析出的文档列表
    for f in files:  # 遍历每个上传文件
        raw = await f.read()  # 异步读取文件字节
        docs = load_file_bytes(f.filename, raw)  # 按扩展名解析为Document列表
        chunks = split_documents(docs)  # 使用LangChain分块
        # 为每个分块追加可追踪元数据，便于后续按文件查询/删除
        for c in chunks:
            c.metadata = dict(c.metadata or {})
            c.metadata["source"] = "file"
            c.metadata["file_name"] = f.filename
        all_docs.extend(chunks)  # 汇总到总列表
    added = add_documents(all_docs)  # 将分块后的文档批量写入向量库
    return IngestResponse(added=added)  # 返回新增条数