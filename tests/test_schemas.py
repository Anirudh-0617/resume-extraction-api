"""Tests for app.schemas: field wrappers, flat LLM schemas, response models."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    Education,
    ErrorResponse,
    Extracted,
    ExtractionResponse,
    FieldStatus,
    HealthResponse,
    IntField,
    ListField,
    LLMResumeData,
    ResumeData,
    StrField,
)


def _str_field(value="Ada Lovelace"):
    return {"value": value, "status": "found", "source_quote": value}


def test_field_status_values_are_stable_strings():
    assert [s.value for s in FieldStatus] == [
        "found",
        "not_found",
        "ambiguous",
        "invalid",
    ]
    assert FieldStatus("found") is FieldStatus.found


def test_extracted_defaults_to_none_value_quote_and_note():
    field = Extracted[str](status=FieldStatus.not_found)
    assert field.value is None
    assert field.source_quote is None
    assert field.note is None


def test_extracted_rejects_unknown_status():
    with pytest.raises(ValidationError):
        Extracted[str](value="x", status="guessed")


def test_extracted_int_coerces_numeric_string_and_rejects_text():
    assert Extracted[int](value="2024", status="found").value == 2024
    with pytest.raises(ValidationError):
        Extracted[int](value="not-a-year", status="found")


def test_extracted_list_round_trips_through_json():
    field = Extracted[list[str]](
        value=["Python", "FastAPI"], status="found", source_quote="Python, FastAPI"
    )
    restored = Extracted[list[str]].model_validate_json(field.model_dump_json())
    assert restored == field


def test_flat_fields_default_value_and_quote_to_none():
    for cls in (StrField, IntField, ListField):
        field = cls(status="not_found")
        assert field.value is None
        assert field.source_quote is None
        assert field.note is None
    assert ListField(status="not_found").source_quotes is None


def test_list_field_keeps_non_contiguous_source_quotes():
    field = ListField(
        value=["Python", "Go"],
        status="found",
        source_quotes=["Python", "Go"],
    )
    assert field.source_quotes == ["Python", "Go"]


def test_education_requires_every_evidence_field():
    payload = {
        "institution": _str_field("CMR Technical Campus"),
        "degree": _str_field("B.Tech CSE"),
        "start_year": {"value": 2024, "status": "found"},
        "end_year": {"value": None, "status": "not_found"},
        "grade": {"value": None, "status": "not_found"},
    }
    edu = Education.model_validate(payload)
    assert edu.start_year.value == 2024
    del payload["grade"]
    with pytest.raises(ValidationError):
        Education.model_validate(payload)


def _resume_payload(field_factory):
    return {
        "full_name": field_factory(),
        "email": field_factory(),
        "phone": field_factory(),
        "location": field_factory(),
        "linkedin_url": field_factory(),
        "github_url": field_factory(),
        "skills": {"value": ["Python"], "status": "found"},
        "education": [],
        "experience": [],
        "projects": {"value": [], "status": "not_found"},
    }


def test_resume_data_and_flat_llm_schema_accept_same_shape():
    payload = _resume_payload(lambda: _str_field())
    assert ResumeData.model_validate(payload).full_name.value == "Ada Lovelace"
    assert LLMResumeData.model_validate(payload).skills.value == ["Python"]


def test_extraction_response_rejects_unknown_text_source():
    payload = {
        "request_id": "req-1",
        "filename": "resume.pdf",
        "pages": 2,
        "text_source": "guesswork",
        "data": _resume_payload(lambda: _str_field()),
        "summary": {"found": 8},
        "warnings": [],
        "processing_ms": {"total": 12.5},
    }
    with pytest.raises(ValidationError):
        ExtractionResponse.model_validate(payload)
    payload["text_source"] = "mixed"
    assert ExtractionResponse.model_validate(payload).text_source == "mixed"


def test_health_response_defaults_status_ok_and_rejects_other_status():
    assert HealthResponse(model="gemini").status == "ok"
    with pytest.raises(ValidationError):
        HealthResponse(status="degraded", model="gemini")


def test_error_response_requires_detail():
    assert ErrorResponse(detail="boom").detail == "boom"
    with pytest.raises(ValidationError):
        ErrorResponse()
