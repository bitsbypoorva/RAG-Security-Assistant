# RAG-Based Security Questionnaire Automation Assistant

Upload your internal security policies once, then upload customer security questionnaires (CSV/XLSX).
The assistant drafts a cited answer for every question, flags low-confidence ones for human review, and
reuses previously approved answers.

**Stack:** Python · FastAPI · PostgreSQL · FAISS · Sentence-Transformers

## Architecture

```
Policy docs (PDF/DOCX/MD/TXT)
   -> structure-aware chunking (section headings, sentence windows with overlap)
   -> Sentence-Transformers embeddings (all-MiniLM-L6-v2) -> PostgreSQL (chunks + vectors)
                                                           -> FAISS index (rebuilt from DB on start/ingest)
Question
   -> 0. Answer history lookup (approved Q&A, cosine >= 0.92) -> reuse
   -> 1. Dense search (FAISS) + sparse search (BM25)
   -> 2. Reciprocal Rank Fusion (hybrid retrieval)
   -> 3. Cross-encoder re-ranking (ms-marco-MiniLM) -> confidence score
   -> 4. Answer generation: extractive by default, or Claude when ANTHROPIC_API_KEY is set (grounded, cited)
   -> status: drafted | needs_review (confidence < threshold) | reused | approved
```

| File | Role |
|---|---|
| `app/ingestion.py` | Text extraction + section-aware chunking |
| `app/embeddings.py` | Sentence-Transformers wrapper (plus offline hash backend for tests) |
| `app/retrieval.py` | FAISS + BM25, RRF fusion, cross-encoder re-ranking |
| `app/answerer.py` | Evidence -> answer with citations and confidence |
| `app/services.py` | Ingestion, answering, answer-history reuse |
| `app/questionnaire.py` | CSV/XLSX parsing and export |
| `app/db.py` | PostgreSQL models: documents, chunks, questionnaires, qa_items |
| `app/main.py` | REST API |

## Run it

```bash
cp .env.example .env
docker compose up --build            # API + PostgreSQL at http://localhost:8000/docs
```

Or locally (SQLite, no Docker):

```bash
pip install -r requirements.txt
DATABASE_URL=sqlite:///./local.db uvicorn app.main:app --reload
```

## Try it

```bash
# 1. Load the knowledge base
for f in data/sample_policies/*.md; do curl -F "file=@$f" localhost:8000/documents; done

# 2. Ask one question
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How quickly do you notify customers after a breach?"}'

# 3. Process a whole questionnaire
curl -F "file=@data/sample_questionnaire.csv" localhost:8000/questionnaires

# 4. Review: approve (or edit) an answer so it feeds the history
curl -X PATCH localhost:8000/items/1 -H 'Content-Type: application/json' -d '{"status":"approved"}'

# 5. Export
curl -o answers.xlsx "localhost:8000/questionnaires/1/export?format=xlsx"
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST/GET/DELETE | `/documents` | Manage the knowledge base |
| POST | `/ask` | Answer a single question |
| POST/GET | `/questionnaires`, `/questionnaires/{id}` | Process and view questionnaires |
| PATCH | `/items/{id}` | Edit an answer / set status (`approved` adds it to history) |
| GET | `/questionnaires/{id}/export?format=xlsx\|csv` | Download answered questionnaire |
| GET | `/history` | Approved answer library |
| GET | `/health` | Status and indexed chunk count |

## Tests

```bash
pytest -q     # runs offline using the hash embedder + lexical reranker
```

## Notes / next steps
- The first run downloads the two Hugging Face models (~100 MB).
- FAISS uses an exact `IndexFlatIP`, ideal up to ~100k chunks; switch to HNSW/IVF beyond that.
- Questionnaires are processed synchronously; move `process_questionnaire` to a background worker for very large files.
- Add auth (API keys/OIDC) before exposing this beyond an internal network.
