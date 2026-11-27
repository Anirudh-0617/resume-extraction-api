"""Pydantic v2 schemas for the API response and structured LLM output."""

from enum import Enum
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class FieldStatus(str, Enum):
    """Extraction and validation status for an individual field."""

    found = "found"
    not_found = "not_found"
    ambiguous = "ambiguous"
    invalid = "invalid"


class Extracted(BaseModel, Generic[T]):
    """Generic field wrapper binding an extracted value to its evidence quote."""

    value: T | None = None
    status: FieldStatus
    source_quote: str | None = None
    note: str | None = None


class Education(BaseModel):
    """Single education entry with per-field evidence."""

    institution: Extracted[str]
    degree: Extracted[str]
    start_year: Extracted[int]
    end_year: Extracted[int]
    grade: Extracted[str]


class Experience(BaseModel):
    """Single work experience entry with per-field evidence."""

    organization: Extracted[str]
    role: Extracted[str]
    start: Extracted[str]
    end: Extracted[str]


class ResumeData(BaseModel):
    """Structured resume payload returned by the extraction API."""

    full_name: Extracted[str]
    email: Extracted[str]
    phone: Extracted[str]
    location: Extracted[str]
    linkedin_url: Extracted[str]
    github_url: Extracted[str]
    skills: Extracted[list[str]]
    education: list[Education]
    experience: list[Experience]
    projects: Extracted[list[str]]


class ExtractionResponse(BaseModel):
    """Top-level API response returned by POST /extract."""

    request_id: str
    filename: str
    pages: int
    text_source: Literal["text_layer", "ocr_vision", "mixed"]
    data: ResumeData
    summary: dict[str, int]
    warnings: list[str]
    processing_ms: dict[str, float]


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: Literal["ok"] = "ok"
    model: str


class ErrorResponse(BaseModel):
    """Standard error payload returned on validation or upstream failures."""

    detail: str


# --- Flat LLM-facing schemas (no Python Generics for Gemini response_schema) ---


class StrField(BaseModel):
    """Flat string extraction field for Gemini structured output."""

    value: str | None = None
    status: FieldStatus = Field(
        description="One of found, not_found, or ambiguous."
    )
    source_quote: str | None = Field(
        default=None,
        description="Exact substring copied verbatim from the document text.",
    )
    note: str | None = Field(
        default=None,
        description="Explanation when status is ambiguous or not_found.",
    )


class IntField(BaseModel):
    """Flat integer extraction field for Gemini structured output."""

    value: int | None = None
    status: FieldStatus = Field(
        description="One of found, not_found, or ambiguous."
    )
    source_quote: str | None = Field(
        default=None,
        description="Exact substring copied verbatim from the document text.",
    )
    note: str | None = Field(
        default=None,
        description="Explanation when status is ambiguous or not_found.",
    )


class ListField(BaseModel):
    """Flat string-list extraction field for Gemini structured output."""

    value: list[str] | None = None
    status: FieldStatus = Field(
        description="One of found, not_found, or ambiguous."
    )
    source_quote: str | None = Field(
        default=None,
        description="Exact substring copied verbatim from the document text.",
    )
    source_quotes: list[str] | None = Field(
        default=None,
        description=(
            "Verbatim substrings from the document when list items appear in "
            "non-contiguous sections."
        ),
    )
    note: str | None = Field(
        default=None,
        description="Explanation when status is ambiguous or not_found.",
    )


class LLMEducation(BaseModel):
    """Flat education entry for Gemini structured output."""

    institution: StrField
    degree: StrField
    start_year: IntField
    end_year: IntField
    grade: StrField


class LLMExperience(BaseModel):
    """Flat experience entry for Gemini structured output."""

    organization: StrField
    role: StrField
    start: StrField
    end: StrField


class LLMResumeData(BaseModel):
    """Flat resume schema passed to Gemini response_schema."""

    full_name: StrField
    email: StrField
    phone: StrField
    location: StrField
    linkedin_url: StrField
    github_url: StrField
    skills: ListField
    education: list[LLMEducation]
    experience: list[LLMExperience]
    projects: ListField
