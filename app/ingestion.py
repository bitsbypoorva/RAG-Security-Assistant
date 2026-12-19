"""Document loading and structure-aware chunking."""
import io
import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6}\s+.+|\d+(\.\d+)*\.?\s+[A-Z][^.!?]{0,80})$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class ChunkData:
    section: str
    text: str


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        lines = []
        for p in d.paragraphs:
            if not p.text.strip():
                lines.append("")
            elif p.style and p.style.name.lower().startswith("heading"):
                lines.append("# " + p.text.strip())
            else:
                lines.append(p.text.strip())
        return "\n".join(lines)
    if name.endswith((".txt", ".md", ".markdown")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported document type: {filename} (use .pdf, .docx, .md or .txt)")


def _sections(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, body) sections using headings, falling back to a single section."""
    sections, heading, buf = [], "", []
    for line in text.splitlines():
        s = line.strip()
        if s and HEADING.match(s):
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf)))
            heading, buf = s.lstrip("# ").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf)))
    return sections


def _sentences(body: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n", body):
        para = " ".join(para.split())
        if para:
            out.extend(s for s in SENT_SPLIT.split(para) if s.strip())
    return out


def chunk_text(text: str, max_words: int = 170, overlap_sentences: int = 2) -> list[ChunkData]:
    """Sentence-aware sliding window inside each section; chunks never cross section boundaries."""
    chunks: list[ChunkData] = []
    for heading, body in _sections(text):
        sents = _sentences(body)
        i = 0
        while i < len(sents):
            words, j = 0, i
            while j < len(sents) and (words == 0 or words + len(sents[j].split()) <= max_words):
                words += len(sents[j].split())
                j += 1
            chunks.append(ChunkData(section=heading, text=" ".join(sents[i:j])))
            if j >= len(sents):
                break
            i = max(j - overlap_sentences, i + 1)
    return chunks
