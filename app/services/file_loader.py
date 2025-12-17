import os  # 导入os模块用于路径与文件操作
import tempfile  # 导入tempfile用于创建临时文件
import re  # 导入正则表达式模块用于文本清理
from typing import List, Dict, Any, Optional  # 导入类型标注所需类型
from langchain_community.document_loaders import (  # 从langchain_community导入多种文档加载器
    TextLoader,  # 纯文本/Markdown文档加载器
    PyPDFLoader,  # PDF文档加载器（基于pypdf）
    Docx2txtLoader,  # DOCX文档加载器（基于docx2txt）
    CSVLoader,  # CSV文档加载器（依赖pandas）
)
from langchain.docstore.document import Document  # 导入Document类型用于表示文档
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 导入递归字符切分器


def _write_temp_file(file_name: str, content_bytes: bytes) -> str:  # 定义私有函数，将上传的字节写入临时文件并返回路径
    suffix = os.path.splitext(file_name)[1]  # 提取文件扩展名作为临时文件后缀
    fd, path = tempfile.mkstemp(suffix=suffix)  # 创建临时文件并返回文件描述符与路径
    os.close(fd)  # 关闭文件描述符以便后续加载器读取
    with open(path, "wb") as f:  # 以二进制写模式打开临时文件
        f.write(content_bytes)  # 写入上传的文件字节内容
    return path  # 返回临时文件路径


def _clean_html_and_markdown(text: str) -> str:
    """清理HTML标签和Markdown标记，保留纯文本内容"""
    # 替换HTML实体
    text = re.sub(r'&lt;', '<', text)
    text = re.sub(r'&gt;', '>', text)
    text = re.sub(r'&amp;', '&', text)
    text = re.sub(r'&quot;', '"', text)
    text = re.sub(r'&nbsp;', ' ', text)
    
    # 移除HTML标签
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # 移除多余空格和空行
    text = re.sub(r'\s+', ' ', text)
    
    # 移除Markdown标记
    text = re.sub(r'[*_~`#]+', '', text)  # 移除强调标记
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # 替换链接为纯文本
    
    return text.strip()


def _extract_structured_content(text: str) -> Dict[str, Any]:
    """从文本中提取结构化内容，如字段名和值"""
    # 尝试识别键值对格式
    pairs = {}

    # 匹配常见的键值对模式: key: value 或 key=value
    for line in text.split('\n'):
        line = line.strip()
        if not line:
            continue

        # 尝试匹配 key: value 格式
        kv_match = re.match(r'^([^:]+):\s*(.*)$', line)
        if kv_match:
            key, value = kv_match.groups()
            pairs[key.strip()] = value.strip()
            continue

        # 尝试匹配 key=value 格式
        kv_match = re.match(r'^([^=]+)=\s*(.*)$', line)
        if kv_match:
            key, value = kv_match.groups()
            pairs[key.strip()] = value.strip()

    return pairs


def _semantic_chunking(text: str, max_chunk_size: int = 1500, min_chunk_size: int = 500) -> List[str]:

    # 如果文本小于最大块大小，直接返回
    if len(text) <= max_chunk_size:
        return [text]
    
    # 定义可能的分隔符，按优先级排序
    separators = [
        "\n\n\n",  # 多个空行（段落间隔）
        "\n\n",    # 段落分隔符
        "。\n",    # 中文句号+换行
        ".\n",     # 英文句号+换行
        "。",      # 中文句号
        ".",       # 英文句号
        "；",      # 中文分号
        ";",       # 英文分号
        "，",      # 中文逗号
        ",",       # 英文逗号
        "\n",      # 单个换行
        " ",       # 空格（最后的选择）
    ]
    
    chunks = []
    current_chunk = ""
    
    # 尝试按结构化字段分块
    structured_data = _extract_structured_content(text)
    if structured_data and len(structured_data) > 1:
        # 如果是结构化数据，尽量保持字段完整性
        field_chunks = []
        current_fields = ""

        for key, value in structured_data.items():
            field_text = f" {key}: {value}"
            
            # 如果当前字段组加上新字段会超过最大块大小，先保存当前块
            if len(current_fields) + len(field_text) + 2 > max_chunk_size and len(current_fields) >= min_chunk_size:
                field_chunks.append(current_fields)
                current_fields = field_text
            else:
                if current_fields:
                    current_fields += "\n"
                current_fields += field_text
        
        # 添加最后一个字段块
        if current_fields:
            field_chunks.append(current_fields)
        
        return field_chunks
    
    # 如果不是结构化数据或结构化处理不理想，使用分隔符分块
    sentences = []
    remaining_text = text
    
    # 首先将文本分割成句子
    for sep in separators:
        if sep in remaining_text:
            parts = remaining_text.split(sep)
            for i, part in enumerate(parts):
                if i < len(parts) - 1:
                    sentences.append(part + sep)
                else:
                    remaining_text = part
                    
            # 如果已经分割出句子，不再使用后续分隔符
            if sentences:
                break
    
    # 如果没有找到任何分隔符，将整个文本作为一个句子
    if not sentences and remaining_text:
        sentences = [remaining_text]
    elif remaining_text:
        sentences.append(remaining_text)
    
    # 根据最大块大小组合句子
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_chunk_size:
            current_chunk += sentence
        else:
            # 如果当前块不为空，添加到结果中
            if current_chunk:
                chunks.append(current_chunk)
            
            # 如果单个句子超过最大块大小，需要强制分割
            if len(sentence) > max_chunk_size:
                # 尝试在空格处分割
                words = sentence.split(' ')
                current_chunk = ""
                for word in words:
                    if len(current_chunk) + len(word) + 1 <= max_chunk_size:
                        if current_chunk:
                            current_chunk += " "
                        current_chunk += word
                    else:
                        chunks.append(current_chunk)
                        current_chunk = word
            else:
                current_chunk = sentence
    
    # 添加最后一个块
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks


def _extract_entity_type_and_id(content: str) -> Dict[str, Any]:
    """从内容中提取实体类型和ID"""
    entity_info = {}
    # 产品ID处理
    product_ids = []
    # 尝试匹配多个ID
    product_ids_match = re.search(r'productIds[:\s=]+([\d,\s]+)', content)
    if product_ids_match:
        product_ids_str = product_ids_match.group(1).strip()
        if product_ids_str:
            product_ids = [pid.strip() for pid in product_ids_str.split(',') if pid.strip()]

    # 如果没有多个ID，尝试匹配单个ID
    if not product_ids:
        product_id_match = re.search(r'productId[:\s=]+(\d+)', content)
        if product_id_match:
            product_ids = [product_id_match.group(1)]

    if product_ids:
        entity_info['product_ids'] = product_ids

    # 分类ID处理
    category_ids = []
    category_ids_match = re.search(r'categoryIds[:\s=]+([\d,\s]+)', content)
    if category_ids_match:
        category_ids_str = category_ids_match.group(1).strip()
        if category_ids_str:
            category_ids = [cid.strip() for cid in category_ids_str.split(',') if cid.strip()]

    if not category_ids:
        category_id_match = re.search(r'categoryId[:\s=]+(\d+)', content)
        if category_id_match:
            category_ids = [category_id_match.group(1)]

    if category_ids:
        entity_info['category_ids'] = category_ids

    # FAQ ID处理
    faq_id_match = re.search(r'faqId[:\s=]+(\d+)', content)
    if faq_id_match:
        entity_info['faq_id'] = faq_id_match.group(1)

    # 文章ID处理
    article_id_match = re.search(r'articleId[:\s=]+(\d+)', content)
    if article_id_match:
        entity_info['article_id'] = article_id_match.group(1)

    # 图片URL处理（支持 image / imageUrl / imageUrls / images / cover / banner）
    # 单图片字段，优先取第一匹配作为主图
    single_image_match = re.search(r'(?:image|imageUrl|cover|banner)[:\s=]+(https?://\S+)', content)
    if single_image_match:
        entity_info['image_url'] = single_image_match.group(1).strip()

    # 多图片字段，逗号或空白/换行分隔，统一收集为列表
    multi_images_match = re.search(r'(?:imageUrls|images)[:\s=]+(.+?)(?:\n|$)', content)
    if multi_images_match:
        raw = multi_images_match.group(1).strip()
        urls = re.findall(r'https?://\S+', raw)
        if urls:
            entity_info['image_urls'] = urls
            if 'image_url' not in entity_info:
                entity_info['image_url'] = urls[0]

    # 分类路径
    category_path_match = re.search(r'categoryFullPath[:\s=]+(.*?)(?:\n|$)', content)
    if category_path_match:
        entity_info['category_path'] = category_path_match.group(1).strip()

    # 确定实体类型
    if 'productName:' in content and ('productId:' in content or 'productIds:' in content):
        entity_info['entity_type'] = 'product'
    elif 'categoryName:' in content and ('categoryId:' in content or 'categoryIds:' in content):
        entity_info['entity_type'] = 'category'
    elif 'faqId:' in content or 'question:' in content or 'faqQuestion:' in content:
        entity_info['entity_type'] = 'faq'
    elif 'articleTitle:' in content or 'articleId:' in content or 'articleIds:' in content:
        entity_info['entity_type'] = 'article'
    elif product_ids:
        entity_info['entity_type'] = 'product'
    elif category_ids:
        entity_info['entity_type'] = 'category'
    elif 'faq_id' in entity_info:
        entity_info['entity_type'] = 'faq'
    elif 'article_id' in entity_info:
        entity_info['entity_type'] = 'article'
    else:
        entity_info['entity_type'] = 'unknown'

    return entity_info


def load_file_bytes(file_name: str, content_bytes: bytes) -> List[Document]:  # 定义公开函数：将上传文件字节解析为Document列表
    temp_path = _write_temp_file(file_name, content_bytes)  # 将字节写入临时文件并获取路径
    try:  # 使用try/finally确保临时文件最终删除
        ext = os.path.splitext(file_name)[1].lower()  # 获取小写扩展名
        if ext in [".txt", ".md"]:  # 若为txt或md
            loader = TextLoader(temp_path, encoding="utf-8")  # 使用TextLoader按utf-8读取
        elif ext == ".pdf":  # 若为pdf
            loader = PyPDFLoader(temp_path)  # 使用PyPDFLoader解析
        elif ext == ".docx":  # 若为docx
            loader = Docx2txtLoader(temp_path)  # 使用Docx2txtLoader解析
        elif ext == ".csv":  # 若为csv
            loader = CSVLoader(temp_path, encoding="utf-8")  # 使用CSVLoader解析
        else:  # 对于不支持的扩展名
            return []  # 直接返回空列表
        docs = loader.load()  # 调用加载器读取并返回Document列表
        
        # 清理文档内容中的HTML和Markdown标记并添加实体元数据
        cleaned_docs = []
        for doc in docs:
            cleaned_content = _clean_html_and_markdown(doc.page_content)
            entity_info = _extract_entity_type_and_id(doc.page_content)

            metadata = dict(doc.metadata or {})
            metadata.update({
                'file_name': file_name,
                'content_type': entity_info.get('entity_type', 'unknown')
            })

            # 添加实体信息到元数据
            for key, value in entity_info.items():
                if key != 'entity_type':  # 已经添加为content_type
                    metadata[key] = value

            # 创建新的Document对象
            cleaned_doc = Document(
                page_content=cleaned_content,
                metadata=metadata
            )
            cleaned_docs.append(cleaned_doc)

        return cleaned_docs
    finally:  # 无论成功或异常都执行
        try:  # 再次使用try避免删除异常影响流程
            os.remove(temp_path)  # 删除临时文件释放磁盘空间
        except Exception:  # 忽略删除失败的异常
            pass  # 不做进一步处理


def split_documents(documents: List[Document], chunk_size: int = 1500, chunk_overlap: int = 200) -> List[Document]:

    if not documents:  # 如果文档列表为空
        return []  # 直接返回空列表
    
    # 按实体类型分组文档
    product_docs = {}  # 产品文档 {product_id: doc}
    category_docs = {}  # 分类文档 {category_id: doc}
    faq_docs = []  # FAQ文档
    article_docs = {}  # 文章文档 {article_id: [doc]}
    other_docs = []  # 其他文档
    
    # 第一步：分类文档
    for doc in documents:
        metadata = doc.metadata or {}
        content_type = metadata.get('content_type', 'unknown')
        
        if content_type == 'product' and 'product_ids' in metadata:
            product_ids = metadata['product_ids']
            if isinstance(product_ids, str):
                product_ids = [pid.strip() for pid in product_ids.split(',') if pid.strip()]
            elif not isinstance(product_ids, list):
                product_ids = []

            for pid in product_ids:
                product_docs.setdefault(pid, []).append(doc)
        elif content_type == 'category' and 'category_ids' in metadata:
            category_ids = metadata['category_ids']
            if isinstance(category_ids, str):
                category_ids = [cid.strip() for cid in category_ids.split(',') if cid.strip()]
            elif not isinstance(category_ids, list):
                category_ids = []

            for cid in category_ids:
                category_docs.setdefault(cid, []).append(doc)
        elif content_type == 'faq':
            faq_docs.append(doc)
        elif content_type == 'article':
            # 支持 articleIds 或单个 articleId
            article_ids = metadata.get('article_ids')
            if not article_ids and 'article_id' in metadata:
                article_ids = [str(metadata.get('article_id'))]

            if isinstance(article_ids, str):
                article_ids = [aid.strip() for aid in article_ids.split(',') if aid.strip()]
            elif not isinstance(article_ids, list) or not article_ids:
                article_ids = []

            for aid in article_ids:
                article_docs.setdefault(aid, []).append(doc)
        else:
            other_docs.append(doc)
    
    result_docs = []
    
    # 第二步：处理产品文档，关联分类信息
    for product_id, doc_list in product_docs.items():
        # product_docs 现在是 {product_id: [doc1, doc2, ...]} 的结构
        for doc in doc_list:
            metadata = doc.metadata or {}
            category_id = metadata.get('category_id')
            
            # 获取关联的分类文档
            category_doc = None
            if category_id and category_id in category_docs:
                category_doc = category_docs[category_id]
            
            # 使用语义分块方法
            chunks = _semantic_chunking(
                doc.page_content,
                max_chunk_size=chunk_size,
                min_chunk_size=chunk_size // 3
            )
            
            # 为每个分块创建新的Document对象
            for i, chunk in enumerate(chunks):
                # 复制原始元数据
                chunk_metadata = dict(metadata)
                # 添加分块信息
                chunk_metadata["chunk_index"] = i
                chunk_metadata["total_chunks"] = len(chunks)
                # 确保doc_type正确设置为product
                chunk_metadata["doc_type"] = "product"
                # 确保content_type也正确设置
                chunk_metadata["content_type"] = "product"
                
                # 如果有关联的分类，添加分类信息
                if "category_path" in metadata:
                    # 如果原始元数据中有category_path，保留它
                    chunk_metadata["category_path"] = metadata["category_path"]
                
                # 创建新的Document
                chunk_doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                result_docs.append(chunk_doc)
    
    # 第三步：处理分类文档
    for category_id, doc_list in category_docs.items():
        # category_docs 现在也是 {category_id: [doc1, doc2, ...]} 的结构
        for doc in doc_list:
            # 使用语义分块方法
            chunks = _semantic_chunking(
                doc.page_content,
                max_chunk_size=chunk_size,
                min_chunk_size=chunk_size // 3
            )
            
            # 为每个分块创建新的Document对象
            for i, chunk in enumerate(chunks):
                # 复制原始元数据
                chunk_metadata = dict(doc.metadata or {})
                # 添加分块信息
                chunk_metadata["chunk_index"] = i
                chunk_metadata["total_chunks"] = len(chunks)
                # 确保doc_type和content_type正确设置
                chunk_metadata["doc_type"] = "category"
                chunk_metadata["content_type"] = "category"
                
                # 创建新的Document
                chunk_doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                result_docs.append(chunk_doc)

    # 第四步：处理文章文档
    for article_id, doc_list in article_docs.items():
        for doc in doc_list:
            chunks = _semantic_chunking(
                doc.page_content,
                max_chunk_size=chunk_size,
                min_chunk_size=chunk_size // 3
            )

            for i, chunk in enumerate(chunks):
                chunk_metadata = dict(doc.metadata or {})
                chunk_metadata["chunk_index"] = i
                chunk_metadata["total_chunks"] = len(chunks)
                chunk_metadata["doc_type"] = "article"
                chunk_metadata["content_type"] = "article"
                # 保留主键与集合
                chunk_metadata["article_id"] = str(article_id)

                chunk_doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                result_docs.append(chunk_doc)

    # 第五步：处理FAQ文档，关联多个产品和分类信息
    for doc in faq_docs:
        metadata = doc.metadata or {}

        # 直接使用元数据中的字段
        product_ids = metadata.get('product_ids', [])
        category_ids = metadata.get('category_ids', [])

        # 确保ID是列表格式
        if isinstance(product_ids, str):
            product_ids = [pid.strip() for pid in product_ids.split(',') if pid.strip()]
        elif not isinstance(product_ids, list):
            product_ids = []

        if isinstance(category_ids, str):
            category_ids = [cid.strip() for cid in category_ids.split(',') if cid.strip()]
        elif not isinstance(category_ids, list):
            category_ids = []

        # 使用语义分块
        chunks = _semantic_chunking(
            doc.page_content,
            max_chunk_size=chunk_size,
            min_chunk_size=chunk_size // 3
        )

        # 为每个分块创建新的Document
        for i, chunk in enumerate(chunks):
            chunk_metadata = dict(metadata)
            chunk_metadata["product_ids"] = product_ids
            chunk_metadata["category_ids"] = category_ids
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            chunk_metadata["doc_type"] = "faq"
            chunk_metadata["content_type"] = "faq"

            # FAQ类型
            if "faqTypes" in chunk_metadata:
                if isinstance(chunk_metadata["faqTypes"], str):
                    chunk_metadata["faq_types"] = [
                        t.strip() for t in chunk_metadata["faqTypes"].split(',') if t.strip()
                    ]
                    del chunk_metadata["faqTypes"]  # 删除旧字段

            # 创建新的文档块
            chunk_doc = Document(
                page_content=chunk,
                metadata=chunk_metadata
            )
            result_docs.append(chunk_doc)
    
    # 第六步：处理其他文档
    for doc in other_docs:
        # 使用语义分块方法
        chunks = _semantic_chunking(
            doc.page_content,
            max_chunk_size=chunk_size,
            min_chunk_size=chunk_size // 3
        )
        
        # 为每个分块创建新的Document对象
        for i, chunk in enumerate(chunks):
            # 复制原始元数据
            chunk_metadata = dict(doc.metadata or {})
            # 添加分块信息
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            # 确保doc_type和content_type正确设置
            chunk_metadata["doc_type"] = "other"
            # 保持原始content_type如果存在，否则设为other
            if "content_type" not in chunk_metadata:
                chunk_metadata["content_type"] = "other"
            
            # 创建新的Document
            chunk_doc = Document(
                page_content=chunk,
                metadata=chunk_metadata
            )
            result_docs.append(chunk_doc)
    
    # 如果结果为空但有输入文档，使用传统的RecursiveCharacterTextSplitter作为后备
    if not result_docs and documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", ".", "；", ";", "，", ",", " "]
        )
        return splitter.split_documents(documents)
    
    return result_docs
