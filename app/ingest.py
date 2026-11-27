"""PDF ingestion and validation (size, magic bytes, integrity, page count)."""

from dataclasses import dataclass
from typing import Protocol

import pymupdf

from app.config import Settings, settings
from app.pdf_lock import PYMUPDF_LOCK


class IngestError(Exception):
    """Raised when an uploaded file fails ingestion validation."""

    def __init__(self, status_code: int, detail: str, error_type: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_type = error_type


@dataclass
class IngestedPDF:
    """Validated and opened PDF document ready for text extraction."""

    doc: pymupdf.Document
    filename: str
    size_bytes: int
    pages: int


_FATAL_MUPDF_WARNINGS = (
    "page tree load failed",
    "non-page object in page tree",
)


def ingest_pdf(
    filename: str,
    content: bytes,
    cfg: Settings = settings,
) -> IngestedPDF:
    """Validate raw uploaded bytes and open them as a PyMuPDF Document.

    Enforces:
    - 400: empty upload
    - 413: file size exceeds cfg.max_file_size_bytes (5 MB default)
    - 415: missing %PDF magic bytes
    - 422: corrupt, encrypted, zero-page, or > cfg.max_pages PDF
    """
    size_bytes = len(content)
    if size_bytes == 0:
        raise IngestError(400, "Uploaded file is empty.", "empty_upload")

    if size_bytes > cfg.max_file_size_bytes:
        max_mb = cfg.max_file_size_bytes // (1024 * 1024)
        raise IngestError(
            413,
            f"Uploaded file exceeds the {max_mb} MB limit.",
            "file_too_large",
        )

    if not content.startswith(b"%PDF"):
        raise IngestError(
            415,
            "Uploaded file is not a PDF (missing %PDF magic bytes).",
            "unsupported_media_type",
        )

    with PYMUPDF_LOCK:
        pymupdf.TOOLS.mupdf_warnings(reset=True)
        try:
            doc = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            pymupdf.TOOLS.mupdf_warnings(reset=True)
            raise IngestError(
                422,
                f"PDF could not be opened (file may be corrupt): {exc}",
                "corrupt_pdf",
            ) from exc

        try:
            if doc.is_encrypted or doc.needs_pass:
                raise IngestError(
                    422,
                    "PDF is encrypted or password-protected and cannot be read.",
                    "encrypted_pdf",
                )

            page_count = doc.page_count
            if page_count <= 0:
                raise IngestError(
                    422,
                    "PDF contains no readable pages.",
                    "empty_pdf",
                )

            if page_count > cfg.max_pages:
                raise IngestError(
                    422,
                    f"PDF has {page_count} pages, which exceeds the maximum of {cfg.max_pages} pages.",
                    "too_many_pages",
                )

            # Touch each page to catch truncated/corrupt PDF cross-reference or page trees.
            for page_index in range(page_count):
                doc.load_page(page_index)

            warnings_text = (pymupdf.TOOLS.mupdf_warnings(reset=True) or "").lower()
            if any(marker in warnings_text for marker in _FATAL_MUPDF_WARNINGS):
                raise IngestError(
                    422,
                    "PDF structure is corrupt or truncated.",
                    "corrupt_pdf",
                )

            if doc.is_repaired and b"%%EOF" not in content[-1024:]:
                raise IngestError(
                    422,
                    "PDF appears truncated or missing its EOF trailer.",
                    "corrupt_pdf",
                )
        except IngestError:
            doc.close()
            raise
        except Exception as exc:
            doc.close()
            raise IngestError(
                422,
                f"PDF is corrupt or unreadable: {exc}",
                "corrupt_pdf",
            ) from exc

    return IngestedPDF(
        doc=doc,
        filename=filename,
        size_bytes=size_bytes,
        pages=page_count,
    )


class _AsyncReadable(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


async def read_upload_bounded(file: _AsyncReadable, max_bytes: int) -> bytes:
    """Read uploaded stream in chunks, stopping at max_bytes + 1 bytes."""
    limit = max_bytes + 1
    chunks: list[bytes] = []
    total = 0
    while total < limit:
        chunk = await file.read(min(64 * 1024, limit - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)
