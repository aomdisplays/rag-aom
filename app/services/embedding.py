from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from app.config import settings

_embedder: Optional[Embeddings] = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


class HFSentenceEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        vecs = self.model.encode(list(texts), normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, text):
        vec = self.model.encode(text, normalize_embeddings=True)
        return vec.tolist()


def get_embedder() -> Embeddings:
    global _embedder
    if _embedder is None:
        backend = (settings.embedding_backend or "openai").lower()
        if backend == "hf" and SentenceTransformer is not None:
            _embedder = HFSentenceEmbeddings(settings.hf_embedding_model)
        else:
            kwargs = {
                "model": settings.embedding_model,
                "api_key": settings.openai_api_key,
            }
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            _embedder = OpenAIEmbeddings(**kwargs)
    return _embedder
