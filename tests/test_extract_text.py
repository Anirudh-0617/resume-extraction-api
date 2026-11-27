"""Phase 2 tests for text extraction, scanned-page detection, and sample assets."""

from pathlib import Path

import pymupdf
import pytest

from app.extract_text import (
    OcrHandlerMissingError,
    extract_document_text,
    render_page_png,
)
from app.schemas import ResumeData

ROOT_DIR = Path(__file__).resolve().parent.parent
PDFS_DIR = ROOT_DIR / "samples" / "pdfs"
EXPECTED_DIR = ROOT_DIR / "samples" / "expected"
INVALID_DIR = ROOT_DIR / "samples" / "invalid"


def test_text_layer_extraction_all_non_scanned_samples() -> None:
    pdf_paths = sorted(PDFS_DIR.glob("*.pdf"))
    assert len(pdf_paths) == 10

    for pdf_path in pdf_paths:
        if pdf_path.name == "09_scanned_image.pdf":
            continue
        doc = pymupdf.open(pdf_path)
        try:
            extracted = extract_document_text(doc)
            assert extracted.text_source == "text_layer"
            assert extracted.scanned_pages == []
            assert extracted.pages == 1
            assert len(extracted.full_text) >= 50
        finally:
            doc.close()


def test_scanned_sample_triggers_200dpi_ocr_callback() -> None:
    scanned_path = PDFS_DIR / "09_scanned_image.pdf"
    doc = pymupdf.open(scanned_path)
    captured_calls: list[tuple[int, bytes]] = []

    def fake_ocr(png_bytes: bytes, page_num: int) -> str:
        captured_calls.append((page_num, png_bytes))
        return "Devansh Patel\nEmail: devansh.patel@example.com"

    try:
        extracted = extract_document_text(doc, ocr_fn=fake_ocr)
        assert extracted.text_source == "ocr_vision"
        assert extracted.scanned_pages == [1]
        assert len(captured_calls) == 1
        page_num, png_bytes = captured_calls[0]
        assert page_num == 1
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert "Devansh Patel" in extracted.full_text
    finally:
        doc.close()


def test_scanned_page_without_ocr_callback_raises() -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Hi")
    try:
        with pytest.raises(OcrHandlerMissingError):
            extract_document_text(doc, ocr_fn=None)
    finally:
        doc.close()


def test_50_char_threshold_and_mixed_source() -> None:
    doc = pymupdf.open()
    # Page 1: >= 50 chars -> text_layer
    doc.new_page().insert_text((72, 72), "A" * 55)
    # Page 2: < 50 chars -> scanned
    doc.new_page().insert_text((72, 72), "Short text")

    try:
        extracted = extract_document_text(
            doc, ocr_fn=lambda png, page_num: f"OCR page {page_num}"
        )
        assert extracted.pages == 2
        assert extracted.text_source == "mixed"
        assert extracted.scanned_pages == [2]
        assert "OCR page 2" in extracted.full_text
    finally:
        doc.close()


def test_render_page_png_respects_dpi() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # 8.5 x 11 inches
    try:
        png = render_page_png(page, dpi=200)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        pix = pymupdf.Pixmap(png)
        # 8.5 * 200 = 1700 px wide, 11 * 200 = 2200 px tall
        assert pix.width == 1700
        assert pix.height == 2200
    finally:
        doc.close()


def test_render_page_png_caps_oversized_page_pixels() -> None:
    doc = pymupdf.open()
    # 10,000 x 10,000 pt (~139 x 139 in) would be ~770 MP at 200 DPI without a cap
    page = doc.new_page(width=10000, height=10000)
    try:
        png = render_page_png(page, dpi=200)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        pix = pymupdf.Pixmap(png)
        assert pix.width * pix.height <= 5_000_000
    finally:
        doc.close()


def test_expected_jsons_match_samples_and_validate_schema() -> None:
    pdf_names = {p.stem for p in PDFS_DIR.glob("*.pdf")}
    expected_paths = sorted(EXPECTED_DIR.glob("*.json"))
    assert {p.stem for p in expected_paths} == pdf_names

    for expected_path in expected_paths:
        data = ResumeData.model_validate_json(expected_path.read_text(encoding="utf-8"))
        assert data.full_name.value


def test_invalid_fixture_files_exist() -> None:
    expected_invalid = {
        "not_a_pdf.pdf",
        "corrupt_truncated.pdf",
        "oversized_6mb.pdf",
        "too_many_pages_11.pdf",
        "empty_file.pdf",
    }
    actual = {p.name for p in INVALID_DIR.iterdir()}
    assert expected_invalid.issubset(actual)


def test_two_column_blocks_keep_multiline_fields_contiguous() -> None:
    from app.validate import normalize_text

    doc = pymupdf.open(PDFS_DIR / "02_two_column_sidebar.pdf")
    try:
        extracted = extract_document_text(doc)
        norm_doc = normalize_text(extracted.full_text)
        assert "b.tech information technology" in norm_doc
        assert "typescript, react, node.js, postgresql, redis, aws" in norm_doc
    finally:
        doc.close()
