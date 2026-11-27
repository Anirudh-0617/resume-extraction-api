"""End-to-end extraction pipeline orchestration."""

import logging
import time
import uuid

from fastapi import HTTPException

from app.config import Settings, settings
from app.extract_text import extract_document_text
from app.ingest import IngestError, ingest_pdf
from app.llm import GeminiClient, LLMError
from app.logging_setup import configure_logging, log_request_summary
from app.pdf_lock import PYMUPDF_LOCK
from app.schemas import ExtractionResponse
from app.validate import validate_resume

logger = configure_logging()


def _log_and_raise_http(
    *,
    request_id: str,
    filename: str,
    size_bytes: int,
    size_truncated: bool = False,
    pages: int | None,
    text_source: str | None,
    stage_ms: dict[str, float],
    total_start: float,
    status_code: int,
    detail: str,
    error_type: str,
    cause: Exception,
) -> None:
    stage_ms["total"] = round((time.perf_counter() - total_start) * 1000, 2)
    exc_info = (type(cause), cause, cause.__traceback__) if status_code >= 500 else None
    log_request_summary(
        logger,
        request_id=request_id,
        filename=filename,
        size_bytes=size_bytes,
        size_truncated=size_truncated,
        pages=pages,
        text_source=text_source,
        status_counts=None,
        per_stage_ms=stage_ms,
        error_type=error_type,
        level=logging.ERROR if status_code >= 500 else logging.WARNING,
        exc_info=exc_info,
    )
    raise HTTPException(status_code=status_code, detail=detail) from cause


def run_extraction(
    filename: str,
    content: bytes,
    cfg: Settings | None = None,
    llm_client: GeminiClient | None = None,
) -> ExtractionResponse:
    """Run the resume extraction pipeline from raw bytes to validated response."""
    active_cfg = cfg if cfg is not None else settings
    request_id = str(uuid.uuid4())
    total_start = time.perf_counter()
    stage_ms: dict[str, float] = {}
    pages: int | None = None
    text_source: str | None = None
    client = llm_client or GeminiClient(cfg=active_cfg)

    ingest_start = time.perf_counter()
    try:
        ingested = ingest_pdf(filename=filename, content=content, cfg=active_cfg)
    except IngestError as exc:
        stage_ms["ingest"] = round((time.perf_counter() - ingest_start) * 1000, 2)
        _log_and_raise_http(
            request_id=request_id,
            filename=filename,
            size_bytes=len(content),
            size_truncated=(len(content) > active_cfg.max_file_size_bytes),
            pages=None,
            text_source=None,
            stage_ms=stage_ms,
            total_start=total_start,
            status_code=exc.status_code,
            detail=exc.detail,
            error_type=exc.error_type,
            cause=exc,
        )
    except Exception as exc:
        stage_ms["ingest"] = round((time.perf_counter() - ingest_start) * 1000, 2)
        _log_and_raise_http(
            request_id=request_id,
            filename=filename,
            size_bytes=len(content),
            pages=None,
            text_source=None,
            stage_ms=stage_ms,
            total_start=total_start,
            status_code=500,
            detail="Internal error during PDF ingestion.",
            error_type=type(exc).__name__,
            cause=exc,
        )

    stage_ms["ingest"] = round((time.perf_counter() - ingest_start) * 1000, 2)
    pages = ingested.pages

    try:
        extract_start = time.perf_counter()
        try:
            extracted = extract_document_text(
                ingested.doc,
                cfg=active_cfg,
                ocr_fn=client.transcribe_page,
            )
            text_source = extracted.text_source
        except LLMError as exc:
            stage_ms["extract"] = round((time.perf_counter() - extract_start) * 1000, 2)
            _log_and_raise_http(
                request_id=request_id,
                filename=filename,
                size_bytes=len(content),
                pages=pages,
                text_source=text_source,
                stage_ms=stage_ms,
                total_start=total_start,
                status_code=exc.status_code,
                detail=exc.detail,
                error_type=exc.error_type,
                cause=exc,
            )
        except Exception as exc:
            stage_ms["extract"] = round((time.perf_counter() - extract_start) * 1000, 2)
            _log_and_raise_http(
                request_id=request_id,
                filename=filename,
                size_bytes=len(content),
                pages=pages,
                text_source=text_source,
                stage_ms=stage_ms,
                total_start=total_start,
                status_code=500,
                detail="Internal error during text extraction.",
                error_type=type(exc).__name__,
                cause=exc,
            )
        stage_ms["extract"] = round((time.perf_counter() - extract_start) * 1000, 2)

        llm_start = time.perf_counter()
        try:
            llm_data = client.extract_resume(extracted.full_text)
        except LLMError as exc:
            stage_ms["llm"] = round((time.perf_counter() - llm_start) * 1000, 2)
            _log_and_raise_http(
                request_id=request_id,
                filename=filename,
                size_bytes=len(content),
                pages=pages,
                text_source=text_source,
                stage_ms=stage_ms,
                total_start=total_start,
                status_code=exc.status_code,
                detail=exc.detail,
                error_type=exc.error_type,
                cause=exc,
            )
        except Exception as exc:
            stage_ms["llm"] = round((time.perf_counter() - llm_start) * 1000, 2)
            _log_and_raise_http(
                request_id=request_id,
                filename=filename,
                size_bytes=len(content),
                pages=pages,
                text_source=text_source,
                stage_ms=stage_ms,
                total_start=total_start,
                status_code=500,
                detail="Internal error during LLM extraction.",
                error_type=type(exc).__name__,
                cause=exc,
            )
        stage_ms["llm"] = round((time.perf_counter() - llm_start) * 1000, 2)

        validate_start = time.perf_counter()
        try:
            validation = validate_resume(llm_data, document_text=extracted.full_text)
        except Exception as exc:
            stage_ms["validate"] = round((time.perf_counter() - validate_start) * 1000, 2)
            _log_and_raise_http(
                request_id=request_id,
                filename=filename,
                size_bytes=len(content),
                pages=pages,
                text_source=text_source,
                stage_ms=stage_ms,
                total_start=total_start,
                status_code=500,
                detail="Internal error during output validation.",
                error_type=type(exc).__name__,
                cause=exc,
            )
        stage_ms["validate"] = round((time.perf_counter() - validate_start) * 1000, 2)
        stage_ms["total"] = round((time.perf_counter() - total_start) * 1000, 2)

        is_partial = (
            validation.summary.get("invalid", 0) > 0
            or validation.summary.get("not_found", 0) > 0
            or validation.summary.get("ambiguous", 0) > 0
        )
        log_request_summary(
            logger,
            request_id=request_id,
            filename=filename,
            size_bytes=len(content),
            pages=pages,
            text_source=text_source,
            status_counts=validation.summary,
            per_stage_ms=stage_ms,
            error_type=None,
            level=logging.WARNING if is_partial else logging.INFO,
        )

        return ExtractionResponse(
            request_id=request_id,
            filename=filename,
            pages=pages,
            text_source=extracted.text_source,
            data=validation.data,
            summary=validation.summary,
            warnings=validation.warnings,
            processing_ms=stage_ms,
        )
    finally:
        with PYMUPDF_LOCK:
            ingested.doc.close()
