"""Business logic: ingest documents, answer questions, reuse approved answers from history."""
import numpy as np
from sqlalchemy.orm import Session

from . import answerer
from .config import settings
from .db import Chunk, Document, QAItem, Questionnaire
from .embeddings import get_embedder
from .ingestion import chunk_text, extract_text
from .retrieval import kb


def ingest_document(db: Session, filename: str, data: bytes) -> Document:
    text = extract_text(filename, data)
    chunks = chunk_text(text, settings.chunk_words, settings.chunk_overlap_sentences)
    if not chunks:
        raise ValueError("No extractable text found in document")
    vecs = get_embedder().encode([f"{c.section}\n{c.text}" if c.section else c.text for c in chunks])
    doc = Document(filename=filename)
    doc.chunks = [Chunk(idx=i, section=c.section, text=c.text, embedding=v.tobytes())
                  for i, (c, v) in enumerate(zip(chunks, vecs))]
    db.add(doc)
    db.commit()
    kb.rebuild()
    return doc


def delete_document(db: Session, doc_id: int) -> bool:
    doc = db.get(Document, doc_id)
    if not doc:
        return False
    db.delete(doc)
    db.commit()
    kb.rebuild()
    return True


def _find_in_history(db: Session, qvec: np.ndarray) -> QAItem | None:
    """Find a previously approved answer to a near-identical question."""
    best, best_sim = None, 0.0
    for it in db.query(QAItem).filter(QAItem.status == "approved", QAItem.question_embedding.isnot(None)):
        sim = float(np.frombuffer(it.question_embedding, dtype=np.float32) @ qvec)
        if sim > best_sim:
            best, best_sim = it, sim
    return best if best_sim >= settings.history_reuse_threshold else None


def answer_question(db: Session, question: str, use_history: bool = True) -> dict:
    qvec = get_embedder().encode([question])[0]
    if use_history:
        prior = _find_in_history(db, qvec)
        if prior:
            return {"answer": prior.answer, "confidence": 1.0, "status": "reused",
                    "sources": [{"ref": 0, "document": f"Approved answer history (item #{prior.id})",
                                 "section": "", "chunk_id": None, "score": 1.0, "excerpt": prior.question}],
                    "question_embedding": qvec.tobytes()}
    res = answerer.generate(question, kb.search(question))
    res["question_embedding"] = qvec.tobytes()
    return res


def process_questionnaire(db: Session, name: str, questions: list[str]) -> Questionnaire:
    qn = Questionnaire(name=name)
    db.add(qn)
    db.flush()
    for pos, q in enumerate(questions, start=1):
        r = answer_question(db, q)
        db.add(QAItem(questionnaire_id=qn.id, position=pos, question=q, answer=r["answer"],
                      confidence=r["confidence"], status=r["status"], sources=r["sources"],
                      question_embedding=r["question_embedding"]))
    db.commit()
    return qn
