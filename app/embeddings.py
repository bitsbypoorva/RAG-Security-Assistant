"""Embedding backends. Production: Sentence-Transformers. 'hash' is an offline stand-in for tests/CI."""
import hashlib
import re
from functools import lru_cache

import numpy as np

from .config import settings

_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic signed feature-hashing of unigrams+bigrams. No model download needed."""
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = _TOKEN.findall(t.lower())
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalize(out)


class STEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        return np.asarray(v, dtype=np.float32)


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


@lru_cache(maxsize=1)
def get_embedder():
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    return STEmbedder(settings.embedding_model)
