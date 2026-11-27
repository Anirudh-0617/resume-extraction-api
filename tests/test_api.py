"""Phase 1 API and ingest validation tests."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.ingest import ingest_pdf, read_upload_bounded
from app.llm import GeminiClient
from app.logging_setup import JsonLineFormatter
from app.main import app
from app.schemas import FieldStatus, ListField, LLMResumeData, StrField

client = TestClient(app)


def _make_pdf_bytes(num_pages: int = 1, text: str = "Sample Resume") -> bytes:
    """Create a valid in-memory PDF with the requested number of pages."""
    doc = pymupdf.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text} - Page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def _make_encrypted_pdf_bytes() -> bytes:
    """Create an encrypted password-protected in-memory PDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret Resume")
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()
    return data


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"] == settings.gemini_model


def test_extract_empty_file_returns_400() -> None:
    resp = client.post(
        "/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_extract_oversized_file_returns_413(caplog) -> None:
    oversized = b"%PDF-1.4\n" + b"0" * (settings.max_file_size_bytes + 1)
    with caplog.at_level("WARNING", logger="resume_extractor"):
        resp = client.post(
            "/extract",
            files={"file": ("huge.pdf", oversized, "application/pdf")},
        )
    assert resp.status_code == 413
    detail = resp.json()["detail"].lower()
    assert "limit" in detail
    assert "bytes" not in detail
    matching = [
        rec for rec in caplog.records
        if getattr(rec, "extra_fields", {}).get("error_type") == "file_too_large"
    ]
    assert len(matching) == 1
    assert matching[0].extra_fields["size_truncated"] is True


def test_extract_non_pdf_renamed_to_pdf_returns_415() -> None:
    resp = client.post(
        "/extract",
        files={"file": ("fake.pdf", b"This is just plain text, not a PDF.", "application/pdf")},
    )
    assert resp.status_code == 415
    assert "%pdf" in resp.json()["detail"].lower()


def test_extract_corrupt_pdf_returns_422() -> None:
    valid_pdf = _make_pdf_bytes(1)
    truncated = valid_pdf[: max(10, len(valid_pdf) // 4)]
    assert truncated.startswith(b"%PDF")
    resp = client.post(
        "/extract",
        files={"file": ("corrupt.pdf", truncated, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "corrupt" in resp.json()["detail"].lower()


def test_extract_garbage_pdf_returns_422() -> None:
    resp = client.post(
        "/extract",
        files={"file": ("garbage.pdf", b"%PDF-1.7\nnot-actually-a-pdf-stream", "application/pdf")},
    )
    assert resp.status_code == 422
    assert "corrupt" in resp.json()["detail"].lower()


def test_extract_encrypted_pdf_returns_422() -> None:
    encrypted = _make_encrypted_pdf_bytes()
    resp = client.post(
        "/extract",
        files={"file": ("encrypted.pdf", encrypted, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "encrypted" in resp.json()["detail"].lower()


def test_extract_too_many_pages_returns_422() -> None:
    eleven_pages = _make_pdf_bytes(settings.max_pages + 1)
    resp = client.post(
        "/extract",
        files={"file": ("long.pdf", eleven_pages, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "pages" in resp.json()["detail"].lower()


def test_ingest_valid_pdf_succeeds() -> None:
    valid = _make_pdf_bytes(2, "Valid Resume")
    ingested = ingest_pdf("valid.pdf", valid)
    try:
        assert ingested.pages == 2
        assert ingested.size_bytes == len(valid)
        assert ingested.filename == "valid.pdf"
    finally:
        ingested.doc.close()


def test_ingest_repaired_xref_pdf_succeeds() -> None:
    valid = _make_pdf_bytes(1, "Candidate Name\nEmail: test@example.com\nSkills: Python, FastAPI")
    # Corrupt startxref offset while keeping %%EOF intact so MuPDF repairs cleanly
    idx = valid.rfind(b"startxref")
    repaired = valid[:idx] + b"startxref\n999999\n%%EOF\n"
    ingested = ingest_pdf("repaired.pdf", repaired)
    try:
        assert ingested.doc.is_repaired is True
        assert ingested.pages == 1
        assert "Candidate Name" in ingested.doc.load_page(0).get_text()
    finally:
        ingested.doc.close()


@pytest.mark.parametrize("fraction", [0.4, 0.6, 0.8, 0.95])
def test_extract_truncated_sample_pdf_returns_422(fraction: float) -> None:
    raw = Path("samples/pdfs/07_experienced_three_jobs.pdf").read_bytes()
    truncated = raw[: int(len(raw) * fraction)]
    resp = client.post(
        "/extract",
        files={"file": ("truncated.pdf", truncated, "application/pdf")},
    )
    assert resp.status_code == 422


def test_ingest_accepts_all_sample_pdfs() -> None:
    sample_pdfs = sorted(Path("samples/pdfs").glob("*.pdf"))
    assert len(sample_pdfs) == 10
    for pdf_path in sample_pdfs:
        ingested = ingest_pdf(pdf_path.name, pdf_path.read_bytes())
        try:
            assert ingested.pages >= 1
        finally:
            ingested.doc.close()


def test_extract_valid_pdf_returns_200_validated_response(monkeypatch) -> None:
    class _MockLLMClient:
        def transcribe_page(self, png_bytes: bytes, page_number: int) -> str:
            return "Valid Resume text"

        def extract_resume(self, document_text: str) -> LLMResumeData:
            return LLMResumeData(
                full_name=StrField(
                    value="Valid Resume",
                    status=FieldStatus.found,
                    source_quote="Valid Resume",
                ),
                email=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                phone=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                location=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                linkedin_url=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                github_url=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                skills=ListField(value=None, status=FieldStatus.not_found, note="Missing"),
                education=[],
                experience=[],
                projects=ListField(value=None, status=FieldStatus.not_found, note="Missing"),
            )

    monkeypatch.setattr("app.pipeline.GeminiClient", lambda cfg=None: _MockLLMClient())
    valid = _make_pdf_bytes(1, "Valid Resume with enough characters to pass text layer check")
    resp = client.post(
        "/extract",
        files={"file": ("valid.pdf", valid, "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "valid.pdf"
    assert body["pages"] == 1
    assert body["text_source"] == "text_layer"
    assert body["data"]["full_name"]["value"] == "Valid Resume"
    assert body["data"]["full_name"]["status"] == "found"
    assert body["summary"] == {"found": 1, "not_found": 7, "ambiguous": 0, "invalid": 0}
    assert set(["ingest", "extract", "llm", "validate", "total"]).issubset(
        body["processing_ms"].keys()
    )


def test_health_does_not_block_while_extract_runs(monkeypatch) -> None:
    class _SlowMockLLMClient:
        def transcribe_page(self, png_bytes: bytes, page_number: int) -> str:
            return "Valid Resume text"

        def extract_resume(self, document_text: str) -> LLMResumeData:
            time.sleep(0.25)
            return LLMResumeData(
                full_name=StrField(
                    value="Valid Resume",
                    status=FieldStatus.found,
                    source_quote="Valid Resume",
                ),
                email=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                phone=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                location=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                linkedin_url=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                github_url=StrField(value=None, status=FieldStatus.not_found, note="Missing"),
                skills=ListField(value=None, status=FieldStatus.not_found, note="Missing"),
                education=[],
                experience=[],
                projects=ListField(value=None, status=FieldStatus.not_found, note="Missing"),
            )

    monkeypatch.setattr("app.pipeline.GeminiClient", lambda cfg=None: _SlowMockLLMClient())
    valid = _make_pdf_bytes(1, "Valid Resume with enough characters to pass text layer check")

    async def _run_concurrent() -> tuple[httpx.Response, httpx.Response, float]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            extract_task = asyncio.create_task(
                ac.post("/extract", files={"file": ("valid.pdf", valid, "application/pdf")})
            )
            await asyncio.sleep(0.03)
            t0 = time.perf_counter()
            health_resp = await ac.get("/health")
            health_elapsed = time.perf_counter() - t0
            extract_resp = await extract_task
            return health_resp, extract_resp, health_elapsed

    health_resp, extract_resp, health_elapsed = asyncio.run(_run_concurrent())
    assert health_resp.status_code == 200
    assert extract_resp.status_code == 200
    assert health_elapsed < 0.15


def test_read_upload_bounded_stops_at_limit_plus_one() -> None:
    class _FakeHugeUpload:
        def __init__(self, chunk_size: int = 1024 * 1024) -> None:
            self.chunk_size = chunk_size
            self.reads = 0

        async def read(self, size: int = -1) -> bytes:
            self.reads += 1
            to_read = self.chunk_size if size < 0 else min(size, self.chunk_size)
            return b"A" * to_read

    fake = _FakeHugeUpload()
    limit = 200 * 1024
    data = asyncio.run(read_upload_bounded(fake, max_bytes=limit))
    assert len(data) == limit + 1
    assert fake.reads <= 5


def test_unexpected_exception_returns_500_and_logs_error_type(monkeypatch, caplog) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("unexpected render failure")

    monkeypatch.setattr("app.pipeline.extract_document_text", _boom)
    valid = _make_pdf_bytes(1, "Valid Resume with enough characters to pass text layer check")

    with caplog.at_level("WARNING", logger="resume_extractor"):
        resp = client.post(
            "/extract",
            files={"file": ("boom.pdf", valid, "application/pdf")},
        )

    assert resp.status_code == 500
    assert "internal error" in resp.json()["detail"].lower()
    matching = [
        rec for rec in caplog.records
        if getattr(rec, "extra_fields", {}).get("error_type") == "RuntimeError"
    ]
    assert len(matching) == 1
    assert matching[0].extra_fields["filename"] == "boom.pdf"
    formatted = JsonLineFormatter().format(matching[0])
    assert "\n" not in formatted
    parsed = json.loads(formatted)
    assert "RuntimeError: unexpected render failure" in parsed["traceback"]


def test_extract_double_llm_validation_failure_returns_502(monkeypatch) -> None:
    class _StubModels:
        def __init__(self, outcomes: list[str]) -> None:
            self._outcomes = list(outcomes)
            self.calls: list[dict[str, Any]] = []

        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            self.calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(text=self._outcomes.pop(0))

    class _StubSDKClient:
        def __init__(self, outcomes: list[str]) -> None:
            self.models = _StubModels(outcomes)

    stub_sdk = _StubSDKClient(["not json at all", '{"broken": true}'])
    monkeypatch.setattr(
        "app.pipeline.GeminiClient",
        lambda cfg=None: GeminiClient(
            cfg=replace(cfg or settings, gemini_api_key="test-key"),
            sdk_client=stub_sdk,
            sleep_fn=lambda _: None,
        ),
    )

    sample_pdf = Path("samples/pdfs/01_fresher_one_column.pdf").read_bytes()
    resp = client.post(
        "/extract",
        files={"file": ("01_fresher_one_column.pdf", sample_pdf, "application/pdf")},
    )

    assert resp.status_code == 502
    assert len(stub_sdk.models.calls) == 2
    assert "invalid" in resp.json()["detail"].lower()
