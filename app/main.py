from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - dependency is declared in requirements
    PdfReader = None

DATA_DIR = Path(os.getenv("DOCUMIND_DATA_DIR", "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "documind.db"
MAX_UPLOAD_BYTES = int(os.getenv("DOCUMIND_MAX_UPLOAD_MB", "25")) * 1024 * 1024
CHUNK_SIZE = max(300, int(os.getenv("DOCUMIND_CHUNK_SIZE", "1000")))
CHUNK_OVERLAP = min(CHUNK_SIZE // 2, max(0, int(os.getenv("DOCUMIND_CHUNK_OVERLAP", "150"))))
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

app = FastAPI(title="DocuMind", version="1.0.0", description="Local-first document search and grounded Q&A")


@contextmanager
def get_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            stored_name TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            page_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            uploaded_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            page_number INTEGER,
            content TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
        """)
        try:
            conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(content, document_id UNINDEXED, chunk_id UNINDEXED, filename UNINDEXED, page_number UNINDEXED)""")
        except sqlite3.OperationalError:
            # SQLite builds without FTS5 retain basic LIKE search support.
            pass


@app.on_event("startup")
def startup() -> None:
    init_db()


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = re.sub(r"\\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_pages(filename: str, payload: bytes) -> tuple[list[tuple[int | None, str]], int]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        if PdfReader is None:
            raise HTTPException(status_code=500, detail="PDF support is unavailable. Install pypdf.")
        try:
            import io
            reader = PdfReader(io.BytesIO(payload))
            pages = [(index + 1, page.extract_text() or "") for index, page in enumerate(reader.pages)]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not read PDF: {exc}") from exc
        if not any(text.strip() for _, text in pages):
            raise HTTPException(status_code=422, detail="No extractable text found. Scanned PDFs require OCR, which this MVP does not include.")
        return pages, len(reader.pages)
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Text documents must be UTF-8 encoded.") from exc
    return [(None, text)], 0


def index_document(document_id: str, filename: str, pages: Iterable[tuple[int | None, str]]) -> int:
    count = 0
    with get_db() as conn:
        for page_number, text in pages:
            for piece in split_text(text):
                cur = conn.execute(
                    "INSERT INTO chunks(document_id,chunk_index,page_number,content) VALUES(?,?,?,?)",
                    (document_id, count, page_number, piece),
                )
                chunk_id = cur.lastrowid
                try:
                    conn.execute(
                        "INSERT INTO chunks_fts(content,document_id,chunk_id,filename,page_number) VALUES(?,?,?,?,?)",
                        (piece, document_id, str(chunk_id), filename, str(page_number or "")),
                    )
                except sqlite3.OperationalError:
                    pass
                count += 1
    return count


def row_to_source(row: sqlite3.Row) -> dict:
    return {
        "document_id": row["document_id"],
        "filename": row["filename"],
        "chunk_id": row["id"],
        "page": row["page_number"],
        "text": row["content"],
    }


def search_chunks(query: str, limit: int = 5) -> list[dict]:
    terms = re.findall(r"[\\w-]+", query.lower())
    if not terms:
        return []
    safe_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:12])
    with get_db() as conn:
        try:
            rows = conn.execute("""
                SELECT c.id,c.document_id,d.filename,c.page_number,c.content,bm25(chunks_fts) rank
                FROM chunks_fts JOIN chunks c ON CAST(chunks_fts.chunk_id AS INTEGER)=c.id
                JOIN documents d ON d.id=c.document_id
                WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?
            """, (safe_query, limit)).fetchall()
        except sqlite3.OperationalError:
            clauses = " OR ".join("lower(c.content) LIKE ?" for _ in terms[:8])
            params = [f"%{term}%" for term in terms[:8]] + [limit]
            rows = conn.execute(f"""
                SELECT c.id,c.document_id,d.filename,c.page_number,c.content
                FROM chunks c JOIN documents d ON d.id=c.document_id
                WHERE {clauses} ORDER BY c.id DESC LIMIT ?
            """, params).fetchall()
    return [row_to_source(row) for row in rows]


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    limit: int = Field(default=5, ge=1, le=10)


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "DocuMind", "mode": "extractive-retrieval"}


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if not filename or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported files: PDF, TXT, and Markdown.")
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    pages, page_count = extract_pages(filename, payload)
    document_id = str(uuid.uuid4())
    stored_name = f"{document_id}{ext}"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = UPLOAD_DIR / stored_name
    stored_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    try:
        with get_db() as conn:
            conn.execute("""INSERT INTO documents(id,filename,stored_name,content_hash,size_bytes,page_count,uploaded_at)
                VALUES(?,?,?,?,?,?,?)""", (document_id, filename, stored_name, digest, len(payload), page_count,
                datetime.now(timezone.utc).isoformat()))
        chunk_count = index_document(document_id, filename, pages)
        with get_db() as conn:
            conn.execute("UPDATE documents SET chunk_count=? WHERE id=?", (chunk_count, document_id))
    except Exception:
        stored_path.unlink(missing_ok=True)
        with get_db() as conn:
            conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
        raise
    return {"id": document_id, "filename": filename, "size_bytes": len(payload),
            "page_count": page_count, "chunk_count": chunk_count}


@app.get("/api/documents")
def list_documents():
    with get_db() as conn:
        rows = conn.execute("SELECT id,filename,size_bytes,page_count,chunk_count,uploaded_at FROM documents ORDER BY uploaded_at DESC").fetchall()
    return [dict(row) for row in rows]


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT stored_name FROM documents WHERE id=?", (document_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        try:
            conn.execute("DELETE FROM chunks_fts WHERE document_id=?", (document_id,))
        except sqlite3.OperationalError:
            pass
        conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
    (UPLOAD_DIR / row["stored_name"]).unlink(missing_ok=True)
    from fastapi.responses import Response
    return Response(status_code=204)


@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=500), limit: int = Query(default=5, ge=1, le=20)):
    results = search_chunks(q, limit)
    return {"query": q, "count": len(results), "results": results}


@app.post("/api/ask")
def ask(payload: AskRequest):
    sources = search_chunks(payload.question, payload.limit)
    if not sources:
        return {"question": payload.question, "answer": "I could not find a matching passage in your indexed documents. Try different keywords or upload the relevant document.", "sources": [], "grounded": False}
    citations = []
    seen = set()
    for source in sources:
        key = (source["document_id"], source["chunk_id"])
        if key not in seen:
            seen.add(key)
            citations.append({"citation": len(citations) + 1, **source})
    answer = "I found these relevant passages in your documents:\n\n" + "\n\n".join(
        f"[{item['citation']}] {item['text']}" for item in citations
    )
    return {"question": payload.question, "answer": answer, "sources": citations, "grounded": True,
            "answer_type": "extractive"}


HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DocuMind</title>
<style>
:root{font-family:Inter,system-ui,sans-serif;color:#20251f;background:#f4f5f2}*{box-sizing:border-box}body{margin:0}header{background:#202b35;color:#fff;padding:25px max(22px,calc((100% - 1100px)/2))}h1{margin:0;font-size:27px}header p{margin:6px 0 0;color:#cbd4db}main{max-width:1100px;margin:28px auto;padding:0 20px}.layout{display:grid;grid-template-columns:330px 1fr;gap:18px}.panel{background:#fff;border:1px solid #e1e5e0;border-radius:14px;padding:18px;margin-bottom:16px}h2{font-size:17px;margin:0 0 14px}button{border:0;border-radius:8px;background:#365e79;color:white;padding:10px 13px;font-weight:650;cursor:pointer}button:hover{background:#25475f}input,textarea{width:100%;padding:11px;border:1px solid #d7ded8;border-radius:8px;font:inherit}textarea{min-height:90px;resize:vertical}.upload{border:1px dashed #b8c5ba;padding:15px;border-radius:10px}.muted{color:#718075;font-size:13px}.doc{padding:10px 0;border-bottom:1px solid #edf0ed;display:flex;justify-content:space-between;gap:8px}.doc:last-child{border:0}.del{background:#f4e9e7;color:#9b4136;padding:6px 9px}.answer{white-space:pre-wrap;line-height:1.6;background:#f7f8f5;border-radius:10px;padding:15px;margin-top:15px}.source{border-left:3px solid #6c8e79;padding:8px 12px;margin:12px 0;background:#fafbf9}.status{min-height:20px;margin-top:8px;color:#526858;font-size:13px}.row{display:flex;gap:9px;align-items:center}.row>*{flex:1}.topline{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}@media(max-width:760px){.layout{grid-template-columns:1fr}header{padding:22px}}
</style></head><body><header><h1>▤ DocuMind</h1><p>Your documents, searchable and understandable. Private by design.</p></header>
<main><div class="layout"><aside><section class="panel"><h2>Add documents</h2><div class="upload"><input id="file" type="file" accept=".pdf,.txt,.md,.markdown"><button id="upload" style="margin-top:12px">Upload and index</button><div class="muted" style="margin-top:8px">PDF, TXT, Markdown · 25 MB max · Local processing</div></div><div id="upload-status" class="status"></div></section>
<section class="panel"><div class="topline"><h2>Library</h2><button id="reload">Refresh</button></div><div id="docs" class="muted">Loading…</div></section></aside>
<section class="panel"><h2>Ask your documents</h2><textarea id="question" placeholder="Ask a question or search for a topic across your documents…"></textarea><div class="row"><button id="ask" style="margin-top:12px">Find an answer</button><button id="search" style="margin-top:12px;background:#e9efeb;color:#344b3a">Search passages</button></div><div id="result" style="margin-top:16px"></div><div class="muted" style="margin-top:15px">Answers are extractive and cite the passages they come from. Scanned PDFs are not OCR-processed in this MVP.</div></section></div></main>
<script>
const $=id=>document.getElementById(id);async function api(url,opts){const r=await fetch(url,opts);if(!r.ok){let m='Request failed';try{m=(await r.json()).detail||m}catch{}throw Error(m)}return r.status===204?null:r.json()}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function refresh(){const docs=await api('/api/documents');$('docs').innerHTML=docs.length?docs.map(d=>`<div class="doc"><div><strong>${esc(d.filename)}</strong><div class="muted">${d.chunk_count} passages · ${(d.size_bytes/1024).toFixed(1)} KB</div></div><button class="del" data-delete="${d.id}">Delete</button></div>`).join(''):'No documents yet. Upload a file to begin.'}
$('reload').onclick=()=>refresh().catch(e=>alert(e.message));$('upload').onclick=async()=>{const f=$('file').files[0];if(!f){$('upload-status').textContent='Choose a file first.';return}const fd=new FormData();fd.append('file',f);$('upload-status').textContent='Uploading and indexing…';try{const d=await api('/api/documents',{method:'POST',body:fd});$('upload-status').textContent=`Indexed ${d.filename}: ${d.chunk_count} passages.`;$('file').value='';await refresh()}catch(e){$('upload-status').textContent=e.message}};
$('docs').addEventListener('click',async e=>{const id=e.target.dataset.delete;if(id&&confirm('Delete this document and its indexed passages?')){try{await api('/api/documents/'+id,{method:'DELETE'});await refresh()}catch(err){alert(err.message)}}});
async function run(path){const q=$('question').value.trim();if(!q){$('result').textContent='Enter a question or search phrase.';return}$('result').textContent='Searching your library…';try{const r=path==='/api/ask'?await api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})}):await api(path+'?q='+encodeURIComponent(q));const src=r.sources||r.results||[];$('result').innerHTML=(r.answer?`<div class="answer">${esc(r.answer)}</div>`:'')+(src.length?'<h2 style="margin-top:18px">Source passages</h2>'+src.map((s,i)=>`<div class="source"><strong>[${s.citation||i+1}] ${esc(s.filename)}${s.page?' · page '+s.page:''}</strong><div style="margin-top:6px">${esc(s.text)}</div></div>`).join(''):'<p class="muted">No matching passages found.</p>')+(r.grounded===false?'<p class="muted">No source supports an answer yet.</p>':'')}catch(e){$('result').textContent=e.message}}
$('ask').onclick=()=>run('/api/ask');$('search').onclick=()=>run('/api/search');$('question').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))run('/api/ask')});refresh().catch(e=>$('docs').textContent=e.message);
</script></body></html>'''
