"""Tests for app.ingest: upload validation gates and bounded reads."""

import asyncio

import pymupdf
import pytest

from app.config import load_settings
from app.ingest import IngestError, ingest_pdf, read_upload_bounded


def _pdf_bytes(pages=1):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Resume page {i + 1} with enough text.")
    data = doc.tobytes()
    doc.close()
    return data


def test_empty_upload_is_400_empty_upload():
    with pytest.raises(IngestError) as exc:
        ingest_pdf("resume.pdf", b"")
    assert exc.value.status_code == 400
    assert exc.value.error_type == "empty_upload"


def test_oversized_upload_is_413_before_magic_check():
    cfg = load_settings()
    oversized = b"not a pdf" + b"x" * cfg.max_file_size_bytes
    with pytest.raises(IngestError) as exc:
        ingest_pdf("resume.pdf", oversized, cfg=cfg)
    assert exc.value.status_code == 413
    assert exc.value.error_type == "file_too_large"


def test_non_pdf_bytes_are_415_unsupported_media_type():
    with pytest.raises(IngestError) as exc:
        ingest_pdf("resume.pdf", b"plain text, definitely not a pdf")
    assert exc.value.status_code == 415
    assert exc.value.error_type == "unsupported_media_type"


def test_corrupt_pdf_with_magic_bytes_is_422():
    with pytest.raises(IngestError) as exc:
        ingest_pdf("resume.pdf", b"%PDF-1.7 this is not a real document body")
    assert exc.value.status_code == 422
    assert exc.value.error_type == "corrupt_pdf"


def test_valid_pdf_ingests_with_page_count_and_size():
    data = _pdf_bytes(pages=2)
    ingested = ingest_pdf("resume.pdf", data)
    try:
        assert ingested.filename == "resume.pdf"
        assert ingested.pages == 2
        assert ingested.size_bytes == len(data)
    finally:
        ingested.doc.close()


def test_too_many_pages_is_422(monkeypatch):
    monkeypatch.setenv("MAX_PAGES", "1")
    cfg = load_settings()
    with pytest.raises(IngestError) as exc:
        ingest_pdf("resume.pdf", _pdf_bytes(pages=2), cfg=cfg)
    assert exc.value.status_code == 422
    assert exc.value.error_type == "too_many_pages"


class _ChunkedUpload:
    def __init__(self, data):
        self._data = data
        self._pos = 0

    async def read(self, size=-1):
        if self._pos >= len(self._data):
            return b""
        end = len(self._data) if size < 0 else min(len(self._data), self._pos + size)
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk


def test_read_upload_bounded_returns_whole_small_upload():
    data = b"x" * 1000
    assert asyncio.run(read_upload_bounded(_ChunkedUpload(data), 5000)) == data


def test_read_upload_bounded_stops_at_max_plus_one():
    data = b"x" * 200_000
    result = asyncio.run(read_upload_bounded(_ChunkedUpload(data), 10_000))
    assert len(result) == 10_001
