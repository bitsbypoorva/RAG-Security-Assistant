"""Hybrid retrieval: FAISS dense search + BM25 sparse search -> Reciprocal Rank Fusion -> re-ranking."""
import math
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings
from .db import Chunk, SessionLocal
from .embeddings import get_embedder

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are be do does did we you your our it this that with by as at from "
           "how what which who when where any have has can will shall should if there their they them".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    filename: str
    section: str
    text: str
    score: float = 0.0       # final (rerank) score, 0..1
    dense_rank: int | None = None
    sparse_rank: int | None = None


class Reranker:
    def __init__(self):
        self.backend = settings.reranker_backend
        self.model = None
        if self.backend == "cross-encoder":
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(settings.reranker_model)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self.backend == "none" or not texts:
            return [0.0] * len(texts)
        if self.model is not None:
            logits = self.model.predict([(query, t) for t in texts])
            return [1 / (1 + math.exp(-float(x))) for x in logits]
        # lexical fallback: fraction of query terms covered (0..1)
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(texts)
        return [len(q & set(tokenize(t))) / len(q) for t in texts]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()


class KnowledgeBase:
    """In-memory FAISS + BM25 indexes rebuilt from the chunks table (the DB is the source of truth)."""

    def __init__(self):
        self._lock = threading.RLock()
        self.index = None
        self.bm25 = None
        self.meta: dict[int, Hit] = {}
        self.ids: list[int] = []

    def rebuild(self):
        emb = get_embedder()
        with self._lock, SessionLocal() as db:
            rows = db.query(Chunk).order_by(Chunk.id).all()
            self.meta = {}
            self.ids = [r.id for r in rows]
            if not rows:
                self.index, self.bm25 = None, None
                return
            for r in rows:
                self.meta[r.id] = Hit(r.id, r.document_id, r.document.filename, r.section, r.text)
            vecs = np.vstack([np.frombuffer(r.embedding, dtype=np.float32) for r in rows])
            index = faiss.IndexIDMap(faiss.IndexFlatIP(emb.dim))  # inner product == cosine (normalised vectors)
            index.add_with_ids(vecs, np.array(self.ids, dtype=np.int64))
            self.index = index
            self.bm25 = BM25Okapi([tokenize(f"{r.section} {r.text}") for r in rows])

    @property
    def size(self) -> int:
        return len(self.ids)

    def search(self, query: str, top_n: int | None = None) -> list[Hit]:
        top_n = top_n or settings.rerank_top_n
        with self._lock:
            if self.index is None:
                return []
            qv = get_embedder().encode([query])
            k = min(settings.dense_k, self.size)
            _, dense_ids = self.index.search(qv, k)
            dense = [int(i) for i in dense_ids[0] if i != -1]

            scores = self.bm25.get_scores(tokenize(query))
            order = np.argsort(scores)[::-1][: settings.sparse_k]
            sparse = [self.ids[i] for i in order if scores[i] > 0]

            # Reciprocal Rank Fusion
            fused: dict[int, float] = {}
            for ranking in (dense, sparse):
                for rank, cid in enumerate(ranking):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank + 1)
            candidates = sorted(fused, key=fused.get, reverse=True)[: max(top_n * 3, 10)]

            hits = []
            for cid in candidates:
                m = self.meta[cid]
                hits.append(Hit(m.chunk_id, m.document_id, m.filename, m.section, m.text,
                                dense_rank=dense.index(cid) + 1 if cid in dense else None,
                                sparse_rank=sparse.index(cid) + 1 if cid in sparse else None))

        # Re-rank candidates with a cross-encoder (or lexical fallback)
        rr = get_reranker().score(query, [f"{h.section}. {h.text}" if h.section else h.text for h in hits])
        for h, s in zip(hits, rr):
            h.score = float(s)
        if get_reranker().backend != "none":
            hits.sort(key=lambda h: h.score, reverse=True)
        else:  # keep fusion order, derive a rough confidence from rank agreement
            for h in hits:
                h.score = 0.5 * (h.dense_rank is not None) + 0.5 * (h.sparse_rank is not None)
        return hits[:top_n]


kb = KnowledgeBase()
