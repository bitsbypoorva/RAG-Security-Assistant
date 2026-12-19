"""Parse uploaded questionnaires (CSV/XLSX) and export answered versions."""
import csv
import io

from openpyxl import Workbook, load_workbook

Q_HEADERS = ("question", "questions", "control", "requirement", "query", "description")


def parse_questions(filename: str, data: bytes) -> list[str]:
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        ws = load_workbook(io.BytesIO(data), read_only=True).active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    elif name.endswith(".csv"):
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig", errors="ignore"))))
    elif name.endswith(".txt"):
        return [l.strip() for l in data.decode("utf-8", errors="ignore").splitlines() if l.strip()]
    else:
        raise ValueError("Unsupported questionnaire type (use .csv, .xlsx or .txt)")
    rows = [r for r in rows if any(c not in (None, "") for c in r)]
    if not rows:
        return []
    header = [str(c or "").strip().lower() for c in rows[0]]
    col = next((i for i, h in enumerate(header) if h in Q_HEADERS), None)
    body = rows[1:] if col is not None else rows
    if col is None:  # no recognised header: use the column with the longest average text
        width = max(len(r) for r in rows)
        col = max(range(width), key=lambda c: sum(len(str(r[c] or "")) for r in rows if c < len(r)))
    return [str(r[col]).strip() for r in body if col < len(r) and str(r[col] or "").strip()]


def export_xlsx(name: str, items) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Answers"
    ws.append(["#", "Question", "Answer", "Confidence", "Status", "Sources"])
    for it in items:
        src = "; ".join(sorted({f"{s['document']} ({s['section']})" if s.get("section") else s["document"]
                                for s in (it.sources or [])[:3]}))
        ws.append([it.position, it.question, it.answer, it.confidence, it.status, src])
    for col, w in zip("ABCDEF", (5, 60, 80, 11, 14, 50)):
        ws.column_dimensions[col].width = w
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_csv(items) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["#", "Question", "Answer", "Confidence", "Status"])
    for it in items:
        w.writerow([it.position, it.question, it.answer, it.confidence, it.status])
    return buf.getvalue().encode("utf-8")
