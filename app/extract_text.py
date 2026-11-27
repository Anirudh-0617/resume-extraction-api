"""PDF text extraction, block-aware reading order, and scanned-page detection."""

from dataclasses import dataclass
import math
from typing import Callable, Literal

import pymupdf

from app.config import Settings, settings
from app.pdf_lock import PYMUPDF_LOCK

OcrCallback = Callable[[bytes, int], str]
MAX_RENDER_PIXELS = 5_000_000


class OcrHandlerMissingError(RuntimeError):
    """Raised when a scanned page is encountered without an OCR callback."""


@dataclass
class ExtractedDocument:
    """Extracted text and source classification across all pages of a PDF."""

    full_text: str
    page_texts: list[str]
    pages: int
    text_source: Literal["text_layer", "ocr_vision", "mixed"]
    scanned_pages: list[int]  # 1-based page numbers that required vision OCR


def render_page_png(
    page: pymupdf.Page,
    dpi: int = 200,
    max_pixels: int = MAX_RENDER_PIXELS,
) -> bytes:
    """Render a PDF page to PNG bytes at the specified DPI, capped at max_pixels."""
    with PYMUPDF_LOCK:
        rect = page.rect
        zoom = dpi / 72.0
        projected_pixels = (rect.width * zoom) * (rect.height * zoom)
        if projected_pixels > max_pixels and rect.width > 0 and rect.height > 0:
            # Slight safety margin prevents MuPDF ceil rounding from nudging past max_pixels.
            capped_zoom = math.sqrt(max_pixels / (rect.width * rect.height)) * 0.995
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(capped_zoom, capped_zoom))
        else:
            pixmap = page.get_pixmap(dpi=dpi)
        return pixmap.tobytes("png")


def _extract_page_blocks_text(page: pymupdf.Page) -> str:
    """Extract sorted text blocks so multi-column layouts do not interleave lines."""
    blocks = [
        block[4].strip()
        for block in page.get_text("blocks", sort=True)
        if block[6] == 0 and block[4].strip()
    ]
    return "\n".join(blocks)


def extract_document_text(
    doc: pymupdf.Document,
    cfg: Settings = settings,
    ocr_fn: OcrCallback | None = None,
) -> ExtractedDocument:
    """Extract text from each PDF page, falling back to OCR for scanned pages.

    A page is classified as scanned when its stripped PyMuPDF text layer has
    fewer than ``cfg.min_text_chars_per_page`` characters (default 50).
    """
    with PYMUPDF_LOCK:
        page_count = doc.page_count

    page_texts: list[str] = []
    scanned_pages: list[int] = []

    for idx in range(page_count):
        png_bytes: bytes | None = None
        with PYMUPDF_LOCK:
            page = doc.load_page(idx)
            raw_text = _extract_page_blocks_text(page)
            if len(raw_text.strip()) < cfg.min_text_chars_per_page:
                if ocr_fn is None:
                    raise OcrHandlerMissingError(
                        f"Page {idx + 1} has fewer than {cfg.min_text_chars_per_page} text "
                        "characters and requires vision OCR."
                    )
                png_bytes = render_page_png(page, dpi=cfg.scanned_render_dpi)

        if png_bytes is not None:
            scanned_pages.append(idx + 1)
            ocr_text = ocr_fn(png_bytes, idx + 1)
            page_texts.append(ocr_text.strip())
        else:
            page_texts.append(raw_text.strip())

    if len(scanned_pages) == 0:
        text_source: Literal["text_layer", "ocr_vision", "mixed"] = "text_layer"
    elif len(scanned_pages) == page_count:
        text_source = "ocr_vision"
    else:
        text_source = "mixed"

    full_text = "\n\n".join(text for text in page_texts if text)
    return ExtractedDocument(
        full_text=full_text,
        page_texts=page_texts,
        pages=page_count,
        text_source=text_source,
        scanned_pages=scanned_pages,
    )
