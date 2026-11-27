"""Phase 5 unit tests for evaluation scoring, skills P/R, latency p95, and report generation."""

from pathlib import Path
import shutil

from app.config import Settings
from app.schemas import (
    Education,
    Experience,
    Extracted,
    ExtractionResponse,
    FieldStatus,
    ResumeData,
)
from eval.run_eval import (
    DEFAULT_EXPECTED_DIR,
    DEFAULT_PDFS_DIR,
    compare_resume_data,
    run_evaluation,
)


def _sample_expected(name: str) -> ResumeData:
    return ResumeData.model_validate_json(
        (DEFAULT_EXPECTED_DIR / f"{name}.json").read_text(encoding="utf-8")
    )


def test_compare_exact_match_scores_100_percent() -> None:
    expected = _sample_expected("01_fresher_one_column")
    comparisons = compare_resume_data("01_fresher_one_column", expected, expected)
    assert len(comparisons) > 0
    assert all(c.outcome == "correct" for c in comparisons)


def test_compare_detects_missing_false_positive_wrong_and_ambiguous() -> None:
    expected = _sample_expected("05_ambiguous_contacts")
    actual = expected.model_copy(deep=True)
    # Missing full_name
    actual.full_name = Extracted(value=None, status=FieldStatus.not_found)
    # Ambiguous phone downgraded to found -> wrong_value
    actual.phone = Extracted(
        value="+91-9700011223",
        status=FieldStatus.found,
        source_quote="Mobile: +91-9700011223",
    )
    # Skills partial match (missing PostgreSQL, extra Rust)
    actual.skills = Extracted(
        value=["Go", "Python", "Kafka", "Kubernetes", "Rust"],
        status=FieldStatus.found,
        source_quote="Go, Python, Kafka, Kubernetes, Rust",
    )

    comps = {c.field_name: c for c in compare_resume_data("05", expected, actual)}
    assert comps["full_name"].outcome == "missing"
    assert comps["phone"].outcome == "wrong_value"
    assert comps["email"].ambiguous_correct is True
    assert comps["skills"].outcome == "wrong_value"
    assert comps["skills"].skills_precision == 4 / 5
    assert comps["skills"].skills_recall == 4 / 5


def test_compare_false_positive_and_grounding_rejection() -> None:
    expected = _sample_expected("04_no_linkedin_github")
    actual = expected.model_copy(deep=True)
    # Expected not_found linkedin_url -> hallucinated value
    actual.linkedin_url = Extracted(
        value="https://linkedin.com/in/fake",
        status=FieldStatus.found,
        source_quote="https://linkedin.com/in/fake",
    )
    # Grounding rejected email
    actual.email = Extracted(
        value=None,
        status=FieldStatus.invalid,
        source_quote="fake",
        note="quote not found in document",
    )

    comps = {c.field_name: c for c in compare_resume_data("04", expected, actual)}
    assert comps["linkedin_url"].outcome == "false_positive"
    assert comps["linkedin_url"].not_found_correct is False
    assert comps["github_url"].outcome == "correct"
    assert comps["github_url"].not_found_correct is True
    assert comps["email"].grounding_rejected is True
    assert comps["email"].outcome == "wrong_value"


def test_run_evaluation_writes_outputs_and_report_markdown(tmp_path: Path) -> None:
    pdfs_dir = tmp_path / "pdfs"
    expected_dir = tmp_path / "expected"
    outputs_dir = tmp_path / "outputs"
    report_path = tmp_path / "report.md"
    pdfs_dir.mkdir()
    expected_dir.mkdir()

    for stem in ("01_fresher_one_column", "04_no_linkedin_github"):
        shutil.copy(DEFAULT_PDFS_DIR / f"{stem}.pdf", pdfs_dir / f"{stem}.pdf")
        shutil.copy(DEFAULT_EXPECTED_DIR / f"{stem}.json", expected_dir / f"{stem}.json")

    def fake_runner(filename: str, content: bytes, cfg: Settings) -> ExtractionResponse:
        stem = Path(filename).stem
        data = _sample_expected(stem)
        return ExtractionResponse(
            request_id=f"req-{stem}",
            filename=filename,
            pages=1,
            text_source="text_layer",
            data=data,
            summary={"found": 10, "not_found": 0, "ambiguous": 0, "invalid": 0},
            warnings=[],
            processing_ms={
                "ingest": 2.0,
                "extract": 5.0,
                "llm": 500.0 if stem.startswith("01") else 700.0,
                "validate": 1.0,
                "total": 508.0 if stem.startswith("01") else 708.0,
            },
        )

    cfg = Settings(
        gemini_api_key="test",
        gemini_model="gemini-3.8-flash",
        max_file_size_bytes=5 * 1024 * 1024,
        max_pages=10,
        min_text_chars_per_page=50,
        scanned_render_dpi=200,
        llm_timeout_seconds=30.0,
        llm_max_retries=2,
        log_level="INFO",
    )
    evals = run_evaluation(
        pdfs_dir=pdfs_dir,
        expected_dir=expected_dir,
        outputs_dir=outputs_dir,
        report_path=report_path,
        cfg=cfg,
        runner_fn=fake_runner,
    )

    assert len(evals) == 2
    assert (outputs_dir / "01_fresher_one_column.json").exists()
    assert (outputs_dir / "04_no_linkedin_github.json").exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "## Per-Field Accuracy" in report_text
    assert "## Per-Document Results" in report_text
    assert "## Latency by Stage (ms)" in report_text
    assert "## Failures and Why" in report_text
    assert "100.0%" in report_text


def test_errored_document_counts_expected_fields_as_missing(tmp_path: Path) -> None:
    from fastapi import HTTPException

    pdfs_dir = tmp_path / "pdfs"
    expected_dir = tmp_path / "expected"
    outputs_dir = tmp_path / "outputs"
    report_path = tmp_path / "report.md"
    pdfs_dir.mkdir()
    expected_dir.mkdir()

    for stem in ("01_fresher_one_column", "04_no_linkedin_github"):
        shutil.copy(DEFAULT_PDFS_DIR / f"{stem}.pdf", pdfs_dir / f"{stem}.pdf")
        shutil.copy(DEFAULT_EXPECTED_DIR / f"{stem}.json", expected_dir / f"{stem}.json")

    def half_failing_runner(filename: str, content: bytes, cfg: Settings) -> ExtractionResponse:
        stem = Path(filename).stem
        if stem == "04_no_linkedin_github":
            raise HTTPException(status_code=503, detail="Gemini unavailable")
        data = _sample_expected(stem)
        return ExtractionResponse(
            request_id="req-ok",
            filename=filename,
            pages=1,
            text_source="text_layer",
            data=data,
            summary={"found": 17, "not_found": 0, "ambiguous": 0, "invalid": 0},
            warnings=[],
            processing_ms={"ingest": 1.0, "extract": 2.0, "llm": 100.0, "validate": 0.5, "total": 103.5},
        )

    cfg = Settings(
        gemini_api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        max_file_size_bytes=5 * 1024 * 1024,
        max_pages=10,
        min_text_chars_per_page=50,
        scanned_render_dpi=200,
        llm_timeout_seconds=30.0,
        llm_max_retries=2,
        log_level="INFO",
    )
    evals = run_evaluation(
        pdfs_dir=pdfs_dir,
        expected_dir=expected_dir,
        outputs_dir=outputs_dir,
        report_path=report_path,
        cfg=cfg,
        runner_fn=half_failing_runner,
    )

    assert len(evals) == 2
    assert evals[0].correct_fields == 17
    assert evals[1].error is not None
    assert evals[1].total_fields == 17
    assert evals[1].correct_fields == 0
    assert all(c.outcome == "missing" for c in evals[1].comparisons)

    report_text = report_path.read_text(encoding="utf-8")
    assert "17/34 (50.0%)" in report_text
    assert "0/2 (0.0%)" in report_text
