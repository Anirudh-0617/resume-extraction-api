"""Phase 3 unit tests for Gemini client (structured output, OCR, retry, repair)."""

import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pymupdf
import pytest

from app.config import Settings
from app.llm import (
    EXTRACTION_SYSTEM_PROMPT,
    GeminiClient,
    LLMOutputError,
    LLMUnavailableError,
)
from app.main import app
from app.pipeline import run_extraction
from app.schemas import LLMResumeData


def _test_settings(api_key: str = "test-key") -> Settings:
    return Settings(
        gemini_api_key=api_key,
        gemini_model="gemini-3.5-flash-lite",
        max_file_size_bytes=5 * 1024 * 1024,
        max_pages=10,
        min_text_chars_per_page=50,
        scanned_render_dpi=200,
        llm_timeout_seconds=30.0,
        llm_max_retries=2,
        log_level="INFO",
    )


def _valid_llm_payload() -> str:
    payload = {
        "full_name": {"value": "Aarav Deshmukh", "status": "found", "source_quote": "Aarav Deshmukh", "note": None},
        "email": {"value": "aarav@example.com", "status": "found", "source_quote": "aarav@example.com", "note": None},
        "phone": {"value": "+91-9811012345", "status": "found", "source_quote": "+91-9811012345", "note": None},
        "location": {"value": "Pune, India", "status": "found", "source_quote": "Pune, India", "note": None},
        "linkedin_url": {"value": None, "status": "not_found", "source_quote": None, "note": "Not present"},
        "github_url": {"value": None, "status": "not_found", "source_quote": None, "note": "Not present"},
        "skills": {"value": ["Python", "FastAPI"], "status": "found", "source_quote": "Python, FastAPI", "note": None},
        "education": [],
        "experience": [],
        "projects": {"value": None, "status": "not_found", "source_quote": None, "note": "Not present"},
    }
    return json.dumps(payload)


class _StubModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class _StubSDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _StubModels(outcomes)


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Aarav Deshmukh\nEmail: aarav@example.com\nSkills: Python, FastAPI")
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_resume_happy_path_structured_config() -> None:
    sdk = _StubSDKClient([_valid_llm_payload()])
    client = GeminiClient(cfg=_test_settings(), sdk_client=sdk, sleep_fn=lambda _: None)

    result = client.extract_resume("Aarav Deshmukh\naarav@example.com")
    assert isinstance(result, LLMResumeData)
    assert result.full_name.value == "Aarav Deshmukh"
    assert len(sdk.models.calls) == 1

    call = sdk.models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].temperature == 0.0
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_schema is LLMResumeData
    assert call["config"].system_instruction == EXTRACTION_SYSTEM_PROMPT


def test_transcribe_page_uses_png_part_and_zero_temp() -> None:
    sdk = _StubSDKClient(["Devansh Patel\ndevansh@example.com"])
    client = GeminiClient(cfg=_test_settings(), sdk_client=sdk, sleep_fn=lambda _: None)

    text = client.transcribe_page(b"\x89PNG\r\n\x1a\nfake", page_number=1)
    assert "Devansh Patel" in text
    call = sdk.models.calls[0]
    assert call["config"].temperature == 0.0
    assert len(call["contents"]) == 2


def test_retries_exponential_backoff_on_429_and_timeout_then_succeeds() -> None:
    sleep_delays: list[float] = []
    rate_limit = genai_errors.ClientError(429, {"error": {"message": "Rate limited"}})
    sdk = _StubSDKClient([rate_limit, TimeoutError("timed out"), _valid_llm_payload()])
    client = GeminiClient(
        cfg=_test_settings(),
        sdk_client=sdk,
        sleep_fn=sleep_delays.append,
        base_backoff_seconds=0.5,
    )

    result = client.extract_resume("resume text")
    assert result.email.value == "aarav@example.com"
    assert sleep_delays == [0.5, 1.0]
    assert len(sdk.models.calls) == 3


def test_exhausted_retries_raises_503_llm_unavailable() -> None:
    sleep_delays: list[float] = []
    server_err = genai_errors.ServerError(503, {"error": {"message": "Unavailable"}})
    sdk = _StubSDKClient([server_err, server_err, server_err])
    client = GeminiClient(
        cfg=_test_settings(),
        sdk_client=sdk,
        sleep_fn=sleep_delays.append,
        base_backoff_seconds=1.0,
    )

    with pytest.raises(LLMUnavailableError) as exc_info:
        client.extract_resume("resume text")
    assert exc_info.value.status_code == 503
    assert sleep_delays == [1.0, 2.0]


def test_non_retryable_client_error_fails_immediately_with_503() -> None:
    sleep_delays: list[float] = []
    bad_req = genai_errors.ClientError(400, {"error": {"message": "Invalid argument"}})
    sdk = _StubSDKClient([bad_req])
    client = GeminiClient(
        cfg=_test_settings(),
        sdk_client=sdk,
        sleep_fn=sleep_delays.append,
    )

    with pytest.raises(LLMUnavailableError):
        client.extract_resume("resume text")
    assert sleep_delays == []
    assert len(sdk.models.calls) == 1


def test_missing_api_key_raises_503() -> None:
    client = GeminiClient(cfg=_test_settings(api_key=""))
    with pytest.raises(LLMUnavailableError) as exc_info:
        client.extract_resume("resume text")
    assert exc_info.value.status_code == 503


def test_pydantic_validation_failure_triggers_single_repair_call() -> None:
    bad_json = '{"full_name": {"value": "Aarav"}}'  # missing required fields
    sdk = _StubSDKClient([bad_json, _valid_llm_payload()])
    client = GeminiClient(cfg=_test_settings(), sdk_client=sdk, sleep_fn=lambda _: None)

    result = client.extract_resume("Aarav Deshmukh")
    assert result.full_name.value == "Aarav Deshmukh"
    assert len(sdk.models.calls) == 2
    repair_prompt = sdk.models.calls[1]["contents"]
    assert "Validation error:" in repair_prompt
    assert bad_json in repair_prompt


def test_double_validation_failure_raises_502_and_logs_raw_output(caplog) -> None:
    sdk = _StubSDKClient(["not json at all", '{"broken": true}'])
    client = GeminiClient(cfg=_test_settings(), sdk_client=sdk, sleep_fn=lambda _: None)

    with pytest.raises(LLMOutputError) as exc_info:
        client.extract_resume("resume text")
    assert exc_info.value.status_code == 502
    assert exc_info.value.raw_output == '{"broken": true}'
    assert '{"broken": true}' in caplog.text


def test_pipeline_maps_llm_502_and_503_to_http_exceptions() -> None:
    pdf_bytes = _make_sample_pdf_bytes()

    failing_502 = GeminiClient(
        cfg=_test_settings(),
        sdk_client=_StubSDKClient(["bad1", "bad2"]),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(Exception) as exc502:
        run_extraction("resume.pdf", pdf_bytes, cfg=_test_settings(), llm_client=failing_502)
    assert getattr(exc502.value, "status_code", None) == 502

    failing_503 = GeminiClient(
        cfg=_test_settings(),
        sdk_client=_StubSDKClient([TimeoutError("t1"), TimeoutError("t2"), TimeoutError("t3")]),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(Exception) as exc503:
        run_extraction("resume.pdf", pdf_bytes, cfg=_test_settings(), llm_client=failing_503)
    assert getattr(exc503.value, "status_code", None) == 503


def test_extract_endpoint_without_api_key_returns_503(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.pipeline.settings", _test_settings(api_key=""))
    client = TestClient(app)
    resp = client.post(
        "/extract",
        files={"file": ("resume.pdf", _make_sample_pdf_bytes(), "application/pdf")},
    )
    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]
