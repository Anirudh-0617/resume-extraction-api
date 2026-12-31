"""Tests for app.pipeline: error mapping and a fake-LLM end-to-end run."""

import pymupdf
import pytest
from fastapi import HTTPException

from app.pipeline import run_extraction
from app.schemas import LLMResumeData


def _not_found_resume():
    field = {"value": None, "status": "not_found", "source_quote": None}
    return LLMResumeData.model_validate(
        {
            "full_name": field,
            "email": field,
            "phone": field,
            "location": field,
            "linkedin_url": field,
            "github_url": field,
            "skills": field,
            "education": [],
            "experience": [],
            "projects": field,
        }
    )


class _FakeGeminiClient:
    """Stand-in with the two methods the pipeline calls; no network."""

    def __init__(self, resume=None):
        self._resume = resume or _not_found_resume()
        self.seen_text = None

    def transcribe_page(self, image_bytes):  # pragma: no cover - text layer used
        raise AssertionError("OCR must not run for a text-layer PDF")

    def extract_resume(self, document_text):
        self.seen_text = document_text
        return self._resume


def _text_pdf_bytes():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Ada Lovelace\nEmail: ada@example.com\nSkills: Python, FastAPI\n"
        "Experience building analytical engines and APIs.",
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_empty_upload_maps_to_400_http_exception():
    with pytest.raises(HTTPException) as exc:
        run_extraction("resume.pdf", b"", llm_client=_FakeGeminiClient())
    assert exc.value.status_code == 400
    assert "empty" in exc.value.detail.lower()


def test_non_pdf_maps_to_415_http_exception():
    with pytest.raises(HTTPException) as exc:
        run_extraction("resume.pdf", b"not a pdf", llm_client=_FakeGeminiClient())
    assert exc.value.status_code == 415


def test_text_layer_pdf_runs_end_to_end_with_fake_llm():
    client = _FakeGeminiClient()
    response = run_extraction("resume.pdf", _text_pdf_bytes(), llm_client=client)
    assert response.filename == "resume.pdf"
    assert response.pages == 1
    assert response.text_source == "text_layer"
    assert "Ada Lovelace" in client.seen_text
    assert response.data.full_name.status.value == "not_found"
    assert response.summary.get("not_found", 0) >= 1
    assert {"ingest", "extract", "llm", "validate", "total"} <= set(
        response.processing_ms
    )
    assert response.request_id


def test_llm_failure_maps_to_its_http_status():
    from app.llm import LLMError

    class _FailingClient(_FakeGeminiClient):
        def extract_resume(self, document_text):
            raise LLMError(503, "upstream unavailable", "llm_unavailable")

    with pytest.raises(HTTPException) as exc:
        run_extraction("resume.pdf", _text_pdf_bytes(), llm_client=_FailingClient())
    assert exc.value.status_code == 503
    assert exc.value.detail == "upstream unavailable"
