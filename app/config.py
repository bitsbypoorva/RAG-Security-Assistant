import os
from dataclasses import dataclass


def _f(name, default):
    return type(default)(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./local.db")
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_backend: str = os.getenv("RERANKER_BACKEND", "cross-encoder")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk_words: int = _f("CHUNK_WORDS", 170)
    chunk_overlap_sentences: int = _f("CHUNK_OVERLAP_SENTENCES", 2)
    dense_k: int = _f("DENSE_K", 20)
    sparse_k: int = _f("SPARSE_K", 20)
    rerank_top_n: int = _f("RERANK_TOP_N", 6)
    confidence_threshold: float = _f("CONFIDENCE_THRESHOLD", 0.35)
    history_reuse_threshold: float = _f("HISTORY_REUSE_THRESHOLD", 0.92)
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "claude-sonnet-5-5")


settings = Settings()
