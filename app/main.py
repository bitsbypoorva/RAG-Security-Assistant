from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import services
from .db import Document, QAItem, Questionnaire, get_db, init_db
from .questionnaire import export_csv, export_xlsx, parse_questions
from .retrieval import kb


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    kb.rebuild()
    yield


app = FastAPI(title="Security Questionnaire Automation Assistant", version="1.0.0", lifespan=lifespan)


class AskIn(BaseModel):
    question: str
    use_history: bool = True


class ItemUpdate(BaseModel):
    answer: str | None = None
    status: str | None = None  # "approved" | "needs_review" | "drafted"


def _item(it: QAItem, full=True) -> dict:
    d = {"id": it.id, "position": it.position, "question": it.question, "answer": it.answer,
         "confidence": it.confidence, "status": it.status}
    if full:
        d["sources"] = it.sources
    return d


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": kb.size}


# ---------- Knowledge base ----------
@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        doc = services.ingest_document(db, file.filename, await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": doc.id, "filename": doc.filename, "chunks": len(doc.chunks)}


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    return [{"id": d.id, "filename": d.filename, "chunks": len(d.chunks), "created_at": d.created_at}
            for d in db.query(Document).order_by(Document.id)]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    if not services.delete_document(db, doc_id):
        raise HTTPException(404, "Document not found")


# ---------- Single question ----------
@app.post("/ask")
def ask(body: AskIn, db: Session = Depends(get_db)):
    if kb.size == 0:
        raise HTTPException(409, "Knowledge base is empty. Upload policy documents first.")
    r = services.answer_question(db, body.question, body.use_history)
    r.pop("question_embedding", None)
    return r


# ---------- Questionnaires ----------
@app.post("/questionnaires", status_code=201)
async def upload_questionnaire(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if kb.size == 0:
        raise HTTPException(409, "Knowledge base is empty. Upload policy documents first.")
    try:
        questions = parse_questions(file.filename, await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not questions:
        raise HTTPException(400, "No questions found in file")
    qn = services.process_questionnaire(db, file.filename, questions)
    items = qn.items
    return {"id": qn.id, "name": qn.name, "total": len(items),
            "needs_review": sum(i.status == "needs_review" for i in items),
            "items": [_item(i, full=False) for i in items]}


@app.get("/questionnaires")
def list_questionnaires(db: Session = Depends(get_db)):
    return [{"id": q.id, "name": q.name, "created_at": q.created_at, "total": len(q.items),
             "approved": sum(i.status == "approved" for i in q.items)}
            for q in db.query(Questionnaire).order_by(Questionnaire.id.desc())]


@app.get("/questionnaires/{qid}")
def get_questionnaire(qid: int, db: Session = Depends(get_db)):
    qn = db.get(Questionnaire, qid)
    if not qn:
        raise HTTPException(404, "Questionnaire not found")
    return {"id": qn.id, "name": qn.name, "items": [_item(i) for i in qn.items]}


@app.patch("/items/{item_id}")
def update_item(item_id: int, body: ItemUpdate, db: Session = Depends(get_db)):
    it = db.get(QAItem, item_id)
    if not it:
        raise HTTPException(404, "Item not found")
    if body.answer is not None:
        it.answer = body.answer
    if body.status is not None:
        if body.status not in {"approved", "needs_review", "drafted"}:
            raise HTTPException(400, "Invalid status")
        it.status = body.status
    db.commit()
    return _item(it)


@app.get("/questionnaires/{qid}/export")
def export(qid: int, format: str = "xlsx", db: Session = Depends(get_db)):
    qn = db.get(Questionnaire, qid)
    if not qn:
        raise HTTPException(404, "Questionnaire not found")
    if format == "csv":
        return Response(export_csv(qn.items), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="answers_{qid}.csv"'})
    return Response(export_xlsx(qn.name, qn.items),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="answers_{qid}.xlsx"'})


@app.get("/history")
def history(db: Session = Depends(get_db)):
    """All approved Q&A pairs: the reusable answer library."""
    return [_item(i, full=False) for i in
            db.query(QAItem).filter(QAItem.status == "approved").order_by(QAItem.id.desc())]
