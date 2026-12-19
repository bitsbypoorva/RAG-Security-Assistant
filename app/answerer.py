"""Turns retrieved evidence into a grounded answer with citations and a confidence score."""
import re

import numpy as np

from .config import settings
from .embeddings import get_embedder
from .retrieval import Hit, tokenize

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

SYSTEM = (
    "You answer security questionnaire questions on behalf of a company. Use ONLY the numbered evidence "
    "excerpts provided. Be concise, factual and written in the first person plural ('We ...'). Cite evidence "
    "inline as [1], [2]. If the evidence does not clearly answer the question, reply exactly: "
    "INSUFFICIENT EVIDENCE."
)


def _extractive(question: str, hits: list[Hit]) -> str:
    """Pick the most relevant sentences from the top chunks (no LLM needed)."""
    emb = get_embedder()
    cands = []
    for n, h in enumerate(hits[:3], start=1):
        for s in SENT.split(" ".join(h.text.split())):
            if len(s.split()) >= 4:
                cands.append((n, s))
    if not cands:
        return ""
    qv = emb.encode([question])[0]
    sv = emb.encode([s for _, s in cands])
    qt = set(tokenize(question))
    scores = []
    for (n, s), v in zip(cands, sv):
        overlap = len(qt & set(tokenize(s))) / max(len(qt), 1)
        scores.append(float(v @ qv) + overlap)
    top = sorted(np.argsort(scores)[::-1][:3])  # keep original reading order
    return " ".join(f"{cands[i][1]} [{cands[i][0]}]" for i in top)


def _llm(question: str, hits: list[Hit]) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    evidence = "\n\n".join(f"[{i}] ({h.filename} - {h.section})\n{h.text}" for i, h in enumerate(hits, start=1))
    msg = client.messages.create(
        model=settings.llm_model, max_tokens=500, system=SYSTEM,
        messages=[{"role": "user", "content": f"Evidence:\n{evidence}\n\nQuestion: {question}"}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def generate(question: str, hits: list[Hit]) -> dict:
    if not hits:
        return {"answer": "", "confidence": 0.0, "status": "needs_review", "sources": []}
    confidence = round(max(h.score for h in hits), 3)
    answer = ""
    if settings.anthropic_api_key:
        try:
            answer = _llm(question, hits)
        except Exception:  # fall back to extractive if the API is unavailable
            answer = ""
    if not answer:
        answer = _extractive(question, hits)
    if answer.upper().startswith("INSUFFICIENT EVIDENCE"):
        answer, confidence = "", min(confidence, 0.1)
    status = "drafted" if answer and confidence >= settings.confidence_threshold else "needs_review"
    sources = [{"ref": i, "document": h.filename, "section": h.section, "chunk_id": h.chunk_id,
                "score": round(h.score, 3), "excerpt": h.text[:300]} for i, h in enumerate(hits, start=1)]
    return {"answer": answer, "confidence": confidence, "status": status, "sources": sources}
