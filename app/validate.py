"""Deterministic grounding checks, field-rule validation, and schema mapping."""

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any, Callable
from urllib.parse import urlparse

from app.schemas import (
    Education,
    Experience,
    Extracted,
    FieldStatus,
    IntField,
    ListField,
    LLMResumeData,
    ResumeData,
    StrField,
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_CHARS_REGEX = re.compile(r"^\+?[\d\s().-]+$")
YEAR_RANGE_REGEX = re.compile(r"\b(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}\b")
MIN_YEAR = 1980
MAX_FUTURE_YEARS = 6


@dataclass
class ValidationResult:
    """Validated API ResumeData alongside summary counts and warnings."""

    data: ResumeData
    summary: dict[str, int]
    warnings: list[str]


def normalize_text(text: str) -> str:
    """Collapse whitespace runs and lowercase text for deterministic matching."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def _contains_token(norm_value: str, norm_text: str) -> bool:
    """Check whether norm_value appears on token boundaries inside norm_text.

    Supports symbol-containing tokens like C++, C#, and .NET while rejecting
    partial word matches such as "Java" inside "JavaScript".
    """
    if not norm_value:
        return False
    escaped = re.escape(norm_value)
    if norm_value[0].isalnum() or norm_value[0] == "_":
        left = r"(?<![a-z0-9_])"
    else:
        left = r"(?:^|(?<=[\s,;:|/(\[\{\"'-]))"
    right = r"(?![a-z0-9_+#])"
    return re.search(f"{left}{escaped}{right}", norm_text) is not None


def _digits_only(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _is_valid_email(value: str) -> str | None:
    if EMAIL_REGEX.match(value.strip()):
        return None
    return "invalid email format"


_UNICODE_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)


def _is_valid_phone(value: str) -> str | None:
    normalized = value.strip().translate(_UNICODE_DASH_TRANSLATION)
    if not PHONE_CHARS_REGEX.match(normalized) or YEAR_RANGE_REGEX.search(normalized):
        return "invalid phone format"
    digit_count = len(_digits_only(normalized))
    if not (10 <= digit_count <= 15):
        return "phone must contain between 10 and 15 digits"
    return None


def _extract_hostname(value: str) -> str:
    raw = value.strip()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    return (parsed.hostname or "").lower()


def _is_valid_linkedin(value: str) -> str | None:
    host = _extract_hostname(value)
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        return None
    return "linkedin_url host must be linkedin.com"


def _is_valid_github(value: str) -> str | None:
    host = _extract_hostname(value)
    if host == "github.com" or host.endswith(".github.com"):
        return None
    return "github_url host must be github.com"


def _resolve_list_quotes(
    raw_field: ListField,
    norm_doc: str,
) -> tuple[list[str], list[str]] | None:
    """Collect and verify one or more verbatim quotes for a list field."""
    candidates: list[str] = []
    if raw_field.source_quotes:
        candidates = [q.strip() for q in raw_field.source_quotes if q and q.strip()]
    elif raw_field.source_quote and raw_field.source_quote.strip():
        whole = raw_field.source_quote.strip()
        if normalize_text(whole) in norm_doc:
            candidates = [whole]
        else:
            candidates = [
                part.strip()
                for part in re.split(r"\s*\|\s*|\n+", whole)
                if part.strip()
            ]

    if not candidates:
        return None

    norm_quotes: list[str] = []
    for quote in candidates:
        nq = normalize_text(quote)
        if not nq or nq not in norm_doc:
            return None
        norm_quotes.append(nq)
    return candidates, norm_quotes


def _validate_single_field(
    field_name: str,
    raw_field: StrField | IntField | ListField,
    norm_doc: str,
    warnings: list[str],
    rule_fn: Callable[[Any], str | None] | None = None,
) -> Extracted[Any]:
    """Ground and validate one LLM field and map it to Extracted[T]."""
    if raw_field.status == FieldStatus.not_found:
        return Extracted(
            value=None,
            status=FieldStatus.not_found,
            source_quote=None,
            note=raw_field.note,
        )

    if raw_field.status == FieldStatus.invalid:
        warnings.append(f"{field_name}: marked invalid by extractor")
        return Extracted(
            value=None,
            status=FieldStatus.invalid,
            source_quote=raw_field.source_quote,
            note=raw_field.note or "marked invalid",
        )

    val = raw_field.value
    is_empty = (
        val is None
        or (isinstance(val, str) and not val.strip())
        or (isinstance(val, list) and len([item for item in val if item.strip()]) == 0)
    )
    if is_empty:
        return Extracted(
            value=None,
            status=FieldStatus.not_found,
            source_quote=None,
            note=raw_field.note or "Not present in document",
        )

    if isinstance(raw_field, ListField) and isinstance(val, list):
        resolved = _resolve_list_quotes(raw_field, norm_doc)
        if resolved is None:
            warnings.append(f"{field_name}: quote not found in document")
            fallback_quote = (
                " | ".join(raw_field.source_quotes)
                if raw_field.source_quotes
                else raw_field.source_quote
            )
            return Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=fallback_quote,
                note="quote not found in document",
            )
        raw_quotes, norm_quotes = resolved
        quote_for_response = raw_quotes[0] if len(raw_quotes) == 1 else " | ".join(raw_quotes)
        cleaned_items = [item.strip() for item in val if item.strip()]
        if not all(
            any(_contains_token(normalize_text(item), nq) for nq in norm_quotes)
            for item in cleaned_items
        ):
            warnings.append(f"{field_name}: one or more list items not found in source_quote")
            return Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=quote_for_response,
                note="value not found in source_quote",
            )
        val = cleaned_items
        quote = quote_for_response
    else:
        quote = raw_field.source_quote
        if not quote or not quote.strip():
            warnings.append(f"{field_name}: quote not found in document")
            return Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=None,
                note="quote not found in document",
            )

        norm_quote = normalize_text(quote)
        if norm_quote not in norm_doc:
            warnings.append(f"{field_name}: quote not found in document")
            return Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=quote,
                note="quote not found in document",
            )

        if isinstance(val, int):
            if not _contains_token(str(val), norm_quote):
                warnings.append(f"{field_name}: integer value not found in source_quote")
                return Extracted(
                    value=None,
                    status=FieldStatus.invalid,
                    source_quote=quote,
                    note="value not found in source_quote",
                )
        else:
            val = val.strip()
            if not _contains_token(normalize_text(val), norm_quote):
                warnings.append(f"{field_name}: value not found in source_quote")
                return Extracted(
                    value=None,
                    status=FieldStatus.invalid,
                    source_quote=quote,
                    note="value not found in source_quote",
                )

    if rule_fn is not None:
        rule_error = rule_fn(val)
        if rule_error is not None:
            warnings.append(f"{field_name}: {rule_error}")
            return Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=quote,
                note=rule_error,
            )

    if raw_field.status == FieldStatus.ambiguous:
        warnings.append(f"{field_name}: ambiguous ({raw_field.note or 'multiple candidates'})")

    return Extracted(
        value=val,
        status=raw_field.status,
        source_quote=quote,
        note=raw_field.note,
    )


def _count_statuses(data: ResumeData) -> dict[str, int]:
    """Count Extracted field statuses across all top-level and nested entries."""
    counts = {status.value: 0 for status in FieldStatus}
    fields: list[Extracted[Any]] = [
        data.full_name,
        data.email,
        data.phone,
        data.location,
        data.linkedin_url,
        data.github_url,
        data.skills,
        data.projects,
    ]
    for edu in data.education:
        fields.extend(
            [edu.institution, edu.degree, edu.start_year, edu.end_year, edu.grade]
        )
    for exp in data.experience:
        fields.extend([exp.organization, exp.role, exp.start, exp.end])

    for field in fields:
        counts[field.status.value] += 1
    return counts


def validate_resume(
    llm_data: LLMResumeData,
    document_text: str,
    *,
    current_year: int | None = None,
) -> ValidationResult:
    """Validate and ground LLMResumeData against the extracted document text."""
    ref_year = current_year if current_year is not None else datetime.now(timezone.utc).year
    max_year = ref_year + MAX_FUTURE_YEARS
    norm_doc = normalize_text(document_text)
    warnings: list[str] = []

    def _valid_year(year: int) -> str | None:
        if MIN_YEAR <= year <= max_year:
            return None
        return f"year must be between {MIN_YEAR} and {max_year}"

    education_entries: list[Education] = []
    for idx, edu in enumerate(llm_data.education):
        prefix = f"education[{idx}]"
        inst = _validate_single_field(f"{prefix}.institution", edu.institution, norm_doc, warnings)
        deg = _validate_single_field(f"{prefix}.degree", edu.degree, norm_doc, warnings)
        start_yr = _validate_single_field(
            f"{prefix}.start_year", edu.start_year, norm_doc, warnings, _valid_year
        )
        end_yr = _validate_single_field(
            f"{prefix}.end_year", edu.end_year, norm_doc, warnings, _valid_year
        )
        grade = _validate_single_field(f"{prefix}.grade", edu.grade, norm_doc, warnings)

        if (
            start_yr.value is not None
            and end_yr.value is not None
            and end_yr.value < start_yr.value
        ):
            warnings.append(
                f"{prefix}.end_year: end_year ({end_yr.value}) is before start_year ({start_yr.value})"
            )
            end_yr = Extracted(
                value=None,
                status=FieldStatus.invalid,
                source_quote=end_yr.source_quote,
                note="end_year is before start_year",
            )

        education_entries.append(
            Education(
                institution=inst,
                degree=deg,
                start_year=start_yr,
                end_year=end_yr,
                grade=grade,
            )
        )

    experience_entries: list[Experience] = []
    for idx, exp in enumerate(llm_data.experience):
        prefix = f"experience[{idx}]"
        experience_entries.append(
            Experience(
                organization=_validate_single_field(
                    f"{prefix}.organization", exp.organization, norm_doc, warnings
                ),
                role=_validate_single_field(f"{prefix}.role", exp.role, norm_doc, warnings),
                start=_validate_single_field(f"{prefix}.start", exp.start, norm_doc, warnings),
                end=_validate_single_field(f"{prefix}.end", exp.end, norm_doc, warnings),
            )
        )

    resume_data = ResumeData(
        full_name=_validate_single_field("full_name", llm_data.full_name, norm_doc, warnings),
        email=_validate_single_field("email", llm_data.email, norm_doc, warnings, _is_valid_email),
        phone=_validate_single_field("phone", llm_data.phone, norm_doc, warnings, _is_valid_phone),
        location=_validate_single_field("location", llm_data.location, norm_doc, warnings),
        linkedin_url=_validate_single_field(
            "linkedin_url", llm_data.linkedin_url, norm_doc, warnings, _is_valid_linkedin
        ),
        github_url=_validate_single_field(
            "github_url", llm_data.github_url, norm_doc, warnings, _is_valid_github
        ),
        skills=_validate_single_field("skills", llm_data.skills, norm_doc, warnings),
        education=education_entries,
        experience=experience_entries,
        projects=_validate_single_field("projects", llm_data.projects, norm_doc, warnings),
    )

    summary = _count_statuses(resume_data)
    return ValidationResult(data=resume_data, summary=summary, warnings=warnings)
