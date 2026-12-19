import io
import pathlib

import pytest
from fastapi.testclient import TestClient

from app.ingestion import chunk_text
from app.main import app

POLICIES = pathlib.Path(__file__).parent.parent / "data" / "sample_policies"
QFILE = pathlib.Path(__file__).parent.parent / "data" / "sample_questionnaire.csv"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        for p in POLICIES.glob("*.md"):
            r = c.post("/documents", files={"file": (p.name, p.read_bytes())})
            assert r.status_code == 201
        yield c


def test_chunking_respects_sections():
    text = "# A\nOne fact here today. Two fact here too. Three fact again now.\n\n# B\nOther section text goes here."
    chunks = chunk_text(text, max_words=8, overlap_sentences=1)
    assert {c.section for c in chunks} == {"A", "B"}
    assert all(len(c.text.split()) <= 14 for c in chunks)


def test_ask_grounded(client):
    r = client.post("/ask", json={"question": "What is the minimum TLS version for data in transit?"}).json()
    assert "TLS 1.2" in r["answer"]
    assert r["sources"][0]["document"] == "encryption_policy.md"


def test_unknown_question_flagged(client):
    r = client.post("/ask", json={"question": "Do you run a bug bounty program for researchers?"}).json()
    assert r["status"] == "needs_review"


def test_questionnaire_flow_and_history(client):
    r = client.post("/questionnaires", files={"file": ("q.csv", QFILE.read_bytes())})
    assert r.status_code == 201
    body = r.json()
    assert body["total"] == 8
    by_q = {i["question"]: i for i in body["items"]}
    assert "72 hours" in by_q["How quickly do you notify customers after a confirmed security breach?"]["answer"]
    assert by_q["Do you have a bug bounty program for researchers?"]["status"] == "needs_review"

    # approve an answer, then ask the identical question again -> reused from history
    item = by_q["Do you enforce multi-factor authentication for access to production systems?"]
    assert client.patch(f"/items/{item['id']}", json={"status": "approved"}).status_code == 200
    again = client.post("/ask", json={"question": item["question"]}).json()
    assert again["status"] == "reused"

    x = client.get(f"/questionnaires/{body['id']}/export?format=xlsx")
    assert x.status_code == 200 and x.content[:2] == b"PK"


def test_delete_document_updates_index(client):
    docs = client.get("/documents").json()
    before = client.get("/health").json()["indexed_chunks"]
    assert client.delete(f"/documents/{docs[0]['id']}").status_code == 204
    assert client.get("/health").json()["indexed_chunks"] < before
