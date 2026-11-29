# DocuMind

A local-first document assistant. Upload PDFs and text files, index their content locally, search across your library, and ask questions with answers grounded in cited source passages. No cloud account or API key is required for the MVP.

## What it does

- Upload PDF, TXT, and Markdown documents
- Extract PDF text with page-level source locations
- Chunk and index documents into a local SQLite database
- Search passages using SQLite full-text search (with a safe fallback)
- Ask questions and receive extractive, source-grounded answers with document/page citations
- List and delete indexed documents
- Browser UI plus JSON API
- Local storage; uploaded originals are kept in `data/uploads/`

> This MVP uses transparent extractive retrieval rather than pretending to be a generative LLM. It returns the most relevant source passages and citations. A pluggable LLM layer is a planned next milestone.

## Requirements

- Python 3.10+
- For PDFs: `pypdf` (installed from `requirements.txt`)

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Files and the SQLite database are stored under `data/` by default. Set `DOCUMIND_DATA_DIR` to change that location.

## API

- `GET /api/health`
- `POST /api/documents` — multipart upload, form field `file`
- `GET /api/documents`
- `DELETE /api/documents/{document_id}`
- `GET /api/search?q=...&limit=...`
- `POST /api/ask` — JSON `{ "question": "...", "limit": 5 }`

Interactive API documentation is available at `/docs`.

## Supported file types and limitations

PDF, TXT, and Markdown are supported. Scanned/image-only PDFs need OCR and will not yield useful text in this version. Very large files are rejected by the configurable upload size limit. The answer endpoint is deliberately extractive: it does not invent a synthesis beyond the retrieved passages.

## Configuration

- `DOCUMIND_DATA_DIR`: storage root (default `./data`)
- `DOCUMIND_MAX_UPLOAD_MB`: maximum upload size (default `25`)
- `DOCUMIND_CHUNK_SIZE`: characters per chunk (default `1000`)
- `DOCUMIND_CHUNK_OVERLAP`: overlap characters (default `150`)

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Privacy and security

DocuMind processes documents on the machine running the server. The MVP has no authentication; keep it bound to localhost and do not expose it to an untrusted network. Do not upload confidential material to a public deployment. Delete a document in the UI/API to remove its indexed content and stored original.

## License

MIT. See [LICENSE](LICENSE).
