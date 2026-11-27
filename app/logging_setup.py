"""Structured single-line JSON logging setup for request telemetry."""

from datetime import datetime, timezone
import json
import logging
import sys
from typing import Any

from app.config import settings


class JsonLineFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> logging.Logger:
    """Configure application logger with JSON line formatting."""
    logger = logging.getLogger("resume_extractor")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLineFormatter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
    logger.propagate = False
    return logger


def log_request_summary(
    logger: logging.Logger,
    *,
    request_id: str,
    filename: str,
    size_bytes: int,
    size_truncated: bool = False,
    pages: int | None,
    text_source: str | None,
    status_counts: dict[str, int] | None,
    per_stage_ms: dict[str, float],
    error_type: str | None = None,
    level: int = logging.INFO,
    exc_info: Any = None,
) -> None:
    """Emit one JSON log line summarizing an extraction request."""
    logger.log(
        level,
        "extraction_request",
        exc_info=exc_info,
        extra={
            "extra_fields": {
                "request_id": request_id,
                "filename": filename,
                "size": size_bytes,
                "size_truncated": size_truncated,
                "pages": pages,
                "text_source": text_source,
                "status_counts": status_counts or {},
                "per_stage_ms": per_stage_ms,
                "error_type": error_type,
            }
        },
    )
