"""Tests for structured JSON logging in app/logging_setup.py."""

import json
import logging
import sys

import pytest

from app.config import settings
from app.logging_setup import (
    JsonLineFormatter,
    configure_logging,
    log_request_summary,
)


def make_record(
    message: str = "hello",
    *,
    level: int = logging.INFO,
    extra_fields: object = None,
    exc_info: object = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="resume_extractor",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=exc_info,  # type: ignore[arg-type]
    )
    if extra_fields is not None:
        record.extra_fields = extra_fields  # type: ignore[attr-defined]
    return record


def test_formatter_emits_single_line_json_with_core_fields() -> None:
    line = JsonLineFormatter().format(make_record("extraction_request"))

    assert "\n" not in line
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "resume_extractor"
    assert payload["message"] == "extraction_request"
    # Timestamp is an ISO-8601 string; parsing must not raise.
    assert payload["timestamp"].endswith("+00:00")


def test_formatter_merges_extra_fields_and_stringifies_values() -> None:
    record = make_record(
        extra_fields={"request_id": "req-1", "pages": 3, "odd": object()}
    )

    payload = json.loads(JsonLineFormatter().format(record))

    assert payload["request_id"] == "req-1"
    assert payload["pages"] == 3
    # Non-JSON-serialisable values fall back to str() instead of raising.
    assert isinstance(payload["odd"], str)


def test_formatter_ignores_non_dict_extra_fields() -> None:
    record = make_record(extra_fields="not-a-dict")

    payload = json.loads(JsonLineFormatter().format(record))

    assert payload["message"] == "hello"
    assert "extra_fields" not in payload


def test_formatter_includes_traceback_when_exc_info_present() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = make_record("failed", level=logging.ERROR, exc_info=sys.exc_info())

    payload = json.loads(JsonLineFormatter().format(record))

    assert payload["level"] == "ERROR"
    assert "ValueError: boom" in payload["traceback"]


@pytest.fixture()
def restore_app_logger():
    """Undo configure_logging()'s global changes after each test."""
    logger = logging.getLogger("resume_extractor")
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate
    logger.handlers = []
    yield logger
    logger.handlers = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_configure_logging_is_idempotent_and_uses_settings_level(
    restore_app_logger: logging.Logger,
) -> None:
    first = configure_logging()
    second = configure_logging()

    assert first is second is restore_app_logger
    # Repeated calls (e.g. app reloads) must not stack duplicate handlers,
    # which would print every request summary multiple times.
    assert len(first.handlers) == 1
    assert isinstance(first.handlers[0].formatter, JsonLineFormatter)
    assert first.level == getattr(logging, settings.log_level, logging.INFO)
    assert first.propagate is False


class _CollectingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _summary_logger() -> tuple[logging.Logger, _CollectingHandler]:
    logger = logging.getLogger("test_request_summary")
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = _CollectingHandler()
    logger.addHandler(handler)
    return logger, handler


def test_log_request_summary_emits_all_telemetry_fields() -> None:
    logger, handler = _summary_logger()

    log_request_summary(
        logger,
        request_id="req-42",
        filename="resume.pdf",
        size_bytes=12345,
        pages=2,
        text_source="embedded",
        status_counts={"found": 5, "missing": 1},
        per_stage_ms={"ingest": 12.5, "llm": 900.0},
    )

    assert len(handler.records) == 1
    payload = json.loads(JsonLineFormatter().format(handler.records[0]))
    assert payload["message"] == "extraction_request"
    assert payload["level"] == "INFO"
    assert payload["request_id"] == "req-42"
    assert payload["filename"] == "resume.pdf"
    assert payload["size"] == 12345
    assert payload["size_truncated"] is False
    assert payload["pages"] == 2
    assert payload["text_source"] == "embedded"
    assert payload["status_counts"] == {"found": 5, "missing": 1}
    assert payload["per_stage_ms"] == {"ingest": 12.5, "llm": 900.0}
    assert payload["error_type"] is None


def test_log_request_summary_defaults_status_counts_and_reports_errors() -> None:
    logger, handler = _summary_logger()

    log_request_summary(
        logger,
        request_id="req-err",
        filename="scan.pdf",
        size_bytes=999,
        size_truncated=True,
        pages=None,
        text_source=None,
        status_counts=None,
        per_stage_ms={},
        error_type="ValueError",
        level=logging.ERROR,
    )

    payload = json.loads(JsonLineFormatter().format(handler.records[0]))
    assert payload["level"] == "ERROR"
    assert payload["size_truncated"] is True
    assert payload["pages"] is None
    assert payload["text_source"] is None
    # None status counts serialise as an empty object, not null, so log
    # consumers can always iterate the field.
    assert payload["status_counts"] == {}
    assert payload["error_type"] == "ValueError"
