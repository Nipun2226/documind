import io

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "documind.db")
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_and_home(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "DocuMind" in client.get("/").text


def test_upload_search_and_grounded_answer(client):
    content = b"The Kopili hydroelectric project is located in Assam. It generates renewable electricity and supports regional power supply."
    response = client.post("/api/documents", files={"file": ("project.txt", io.BytesIO(content), "text/plain")})
    assert response.status_code == 201
    doc = response.json()
    assert doc["chunk_count"] >= 1
    search = client.get("/api/search", params={"q": "Kopili hydroelectric Assam"}).json()
    assert search["count"] >= 1
    assert "Kopili" in search["results"][0]["text"]
    answer = client.post("/api/ask", json={"question": "Where is the Kopili hydroelectric project located?"}).json()
    assert answer["grounded"] is True
    assert answer["sources"][0]["filename"] == "project.txt"
    assert "Assam" in answer["answer"]


def test_delete_document_removes_index_and_file(client):
    response = client.post("/api/documents", files={"file": ("notes.md", io.BytesIO(b"Local documents are private."), "text/markdown")})
    document_id = response.json()["id"]
    assert client.delete(f"/api/documents/{document_id}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.get("/api/search", params={"q": "private documents"}).json()["count"] == 0


def test_rejects_unsupported_and_oversized_files(client, monkeypatch):
    unsupported = client.post("/api/documents", files={"file": ("image.png", b"not a doc", "image/png")})
    assert unsupported.status_code == 415
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 4)
    oversized = client.post("/api/documents", files={"file": ("large.txt", b"12345", "text/plain")})
    assert oversized.status_code == 413


def test_ask_requires_question(client):
    assert client.post("/api/ask", json={"question": "?"}).status_code == 422
