"""Evaluate the extraction pipeline on all sample PDFs and write eval/report.md."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable

from fastapi import HTTPException

from app.config import Settings, settings
from app.pipeline import run_extraction
from app.schemas import Extracted, ExtractionResponse, FieldStatus, ResumeData

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PDFS_DIR = ROOT_DIR / "samples" / "pdfs"
DEFAULT_EXPECTED_DIR = ROOT_DIR / "samples" / "expected"
DEFAULT_OUTPUTS_DIR = ROOT_DIR / "samples" / "outputs"
DEFAULT_REPORT_PATH = ROOT_DIR / "eval" / "report.md"

GROUNDING_NOTES = {"quote not found in document", "value not found in source_quote"}


def normalize_value(text: str) -> str:
    """Normalize string for comparison: lowercase, trim, collapse spaces."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def _skills_metrics(
    expected_items: list[str] | None,
    actual_items: list[str] | None,
) -> tuple[float, float]:
    exp_set = {normalize_value(x) for x in (expected_items or []) if x.strip()}
    act_set = {normalize_value(x) for x in (actual_items or []) if x.strip()}
    if not exp_set and not act_set:
        return 1.0, 1.0
    if not act_set:
        return 0.0, 0.0
    if not exp_set:
        return 0.0, 1.0
    overlap = len(exp_set & act_set)
    precision = overlap / len(act_set)
    recall = overlap / len(exp_set)
    return precision, recall


@dataclass
class FieldComparison:
    """Comparison result for a single field in one document."""

    doc_name: str
    field_name: str
    base_field: str
    outcome: str  # "correct" | "missing" | "wrong_value" | "false_positive"
    expected_status: FieldStatus
    actual_status: FieldStatus
    expected_value: Any
    actual_value: Any
    cause: str | None = None
    is_not_found_case: bool = False
    not_found_correct: bool = False
    is_ambiguous_case: bool = False
    ambiguous_correct: bool = False
    grounding_rejected: bool = False
    skills_precision: float | None = None
    skills_recall: float | None = None


@dataclass
class DocumentEval:
    """Evaluation summary for one sample resume."""

    doc_name: str
    pages: int = 0
    text_source: str = "error"
    comparisons: list[FieldComparison] = field(default_factory=list)
    processing_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def total_fields(self) -> int:
        return len(self.comparisons)

    @property
    def correct_fields(self) -> int:
        return sum(1 for c in self.comparisons if c.outcome == "correct")

    @property
    def accuracy(self) -> float:
        if not self.comparisons:
            return 0.0
        return self.correct_fields / len(self.comparisons)


def compare_field(
    doc_name: str,
    field_name: str,
    base_field: str,
    expected: Extracted[Any],
    actual: Extracted[Any],
) -> FieldComparison:
    """Compare one Extracted field against ground truth."""
    grounding_rejected = (
        actual.status == FieldStatus.invalid and (actual.note or "") in GROUNDING_NOTES
    )

    skills_p: float | None = None
    skills_r: float | None = None
    if base_field == "skills":
        skills_p, skills_r = _skills_metrics(
            expected.value if isinstance(expected.value, list) else None,
            actual.value if isinstance(actual.value, list) else None,
        )

    # Case 1: expected not_found
    if expected.status == FieldStatus.not_found:
        if actual.status == FieldStatus.not_found:
            return FieldComparison(
                doc_name=doc_name,
                field_name=field_name,
                base_field=base_field,
                outcome="correct",
                expected_status=expected.status,
                actual_status=actual.status,
                expected_value=expected.value,
                actual_value=actual.value,
                is_not_found_case=True,
                not_found_correct=True,
                grounding_rejected=grounding_rejected,
                skills_precision=skills_p,
                skills_recall=skills_r,
            )
        if actual.value is not None:
            return FieldComparison(
                doc_name=doc_name,
                field_name=field_name,
                base_field=base_field,
                outcome="false_positive",
                expected_status=expected.status,
                actual_status=actual.status,
                expected_value=None,
                actual_value=actual.value,
                cause=f"Expected not_found, got {actual.value!r}",
                is_not_found_case=True,
                not_found_correct=False,
                grounding_rejected=grounding_rejected,
                skills_precision=skills_p,
                skills_recall=skills_r,
            )
        return FieldComparison(
            doc_name=doc_name,
            field_name=field_name,
            base_field=base_field,
            outcome="wrong_value",
            expected_status=expected.status,
            actual_status=actual.status,
            expected_value=None,
            actual_value=actual.value,
            cause=f"Expected not_found, got status {actual.status.value} ({actual.note})",
            is_not_found_case=True,
            not_found_correct=False,
            grounding_rejected=grounding_rejected,
            skills_precision=skills_p,
            skills_recall=skills_r,
        )

    # Case 2: expected found or ambiguous
    is_ambiguous = expected.status == FieldStatus.ambiguous
    if actual.status == FieldStatus.not_found:
        return FieldComparison(
            doc_name=doc_name,
            field_name=field_name,
            base_field=base_field,
            outcome="missing",
            expected_status=expected.status,
            actual_status=actual.status,
            expected_value=expected.value,
            actual_value=None,
            cause="Expected found, got not_found",
            is_ambiguous_case=is_ambiguous,
            grounding_rejected=grounding_rejected,
            skills_precision=skills_p,
            skills_recall=skills_r,
        )

    if actual.status == FieldStatus.invalid:
        return FieldComparison(
            doc_name=doc_name,
            field_name=field_name,
            base_field=base_field,
            outcome="wrong_value",
            expected_status=expected.status,
            actual_status=actual.status,
            expected_value=expected.value,
            actual_value=actual.value,
            cause=f"Validation rejected ({actual.note})",
            is_ambiguous_case=is_ambiguous,
            grounding_rejected=grounding_rejected,
            skills_precision=skills_p,
            skills_recall=skills_r,
        )

    if is_ambiguous and actual.status != FieldStatus.ambiguous:
        return FieldComparison(
            doc_name=doc_name,
            field_name=field_name,
            base_field=base_field,
            outcome="wrong_value",
            expected_status=expected.status,
            actual_status=actual.status,
            expected_value=expected.value,
            actual_value=actual.value,
            cause=f"Expected ambiguous status, got {actual.status.value}",
            is_ambiguous_case=True,
            ambiguous_correct=False,
            grounding_rejected=grounding_rejected,
            skills_precision=skills_p,
            skills_recall=skills_r,
        )

    if not is_ambiguous and actual.status == FieldStatus.ambiguous:
        return FieldComparison(
            doc_name=doc_name,
            field_name=field_name,
            base_field=base_field,
            outcome="wrong_value",
            expected_status=expected.status,
            actual_status=actual.status,
            expected_value=expected.value,
            actual_value=actual.value,
            cause="Expected found status, got ambiguous",
            grounding_rejected=grounding_rejected,
            skills_precision=skills_p,
            skills_recall=skills_r,
        )

    # Value comparison
    if isinstance(expected.value, list) and isinstance(actual.value, list):
        exp_set = {normalize_value(x) for x in expected.value if x.strip()}
        act_set = {normalize_value(x) for x in actual.value if x.strip()}
        matched = exp_set == act_set
        if not matched:
            missing_items = sorted(exp_set - act_set)
            extra_items = sorted(act_set - exp_set)
            cause = f"Set mismatch (missing={missing_items}, extra={extra_items})"
        else:
            cause = None
    elif isinstance(expected.value, int) and isinstance(actual.value, int):
        matched = expected.value == actual.value
        cause = None if matched else f"Expected {expected.value}, got {actual.value}"
    elif isinstance(expected.value, str) and isinstance(actual.value, str):
        matched = normalize_value(expected.value) == normalize_value(actual.value)
        cause = None if matched else f"Expected {expected.value!r}, got {actual.value!r}"
    else:
        matched = expected.value == actual.value
        cause = None if matched else f"Expected {expected.value!r}, got {actual.value!r}"

    return FieldComparison(
        doc_name=doc_name,
        field_name=field_name,
        base_field=base_field,
        outcome="correct" if matched else "wrong_value",
        expected_status=expected.status,
        actual_status=actual.status,
        expected_value=expected.value,
        actual_value=actual.value,
        cause=cause,
        is_ambiguous_case=is_ambiguous,
        ambiguous_correct=is_ambiguous and matched,
        grounding_rejected=grounding_rejected,
        skills_precision=skills_p,
        skills_recall=skills_r,
    )


def compare_resume_data(
    doc_name: str,
    expected: ResumeData,
    actual: ResumeData,
) -> list[FieldComparison]:
    """Compare all fields of an extracted ResumeData against expected ground truth."""
    comparisons: list[FieldComparison] = []

    scalar_fields = [
        "full_name",
        "email",
        "phone",
        "location",
        "linkedin_url",
        "github_url",
        "skills",
        "projects",
    ]
    for name in scalar_fields:
        comparisons.append(
            compare_field(
                doc_name,
                name,
                name,
                getattr(expected, name),
                getattr(actual, name),
            )
        )

    # Compare education entries by index
    edu_fields = ["institution", "degree", "start_year", "end_year", "grade"]
    max_edu = max(len(expected.education), len(actual.education))
    for idx in range(max_edu):
        for sub in edu_fields:
            exp_f = (
                getattr(expected.education[idx], sub)
                if idx < len(expected.education)
                else Extracted(value=None, status=FieldStatus.not_found)
            )
            act_f = (
                getattr(actual.education[idx], sub)
                if idx < len(actual.education)
                else Extracted(value=None, status=FieldStatus.not_found)
            )
            comparisons.append(
                compare_field(
                    doc_name,
                    f"education[{idx}].{sub}",
                    f"education.{sub}",
                    exp_f,
                    act_f,
                )
            )

    # Compare experience entries by index
    exp_fields = ["organization", "role", "start", "end"]
    max_exp = max(len(expected.experience), len(actual.experience))
    for idx in range(max_exp):
        for sub in exp_fields:
            exp_f = (
                getattr(expected.experience[idx], sub)
                if idx < len(expected.experience)
                else Extracted(value=None, status=FieldStatus.not_found)
            )
            act_f = (
                getattr(actual.experience[idx], sub)
                if idx < len(actual.experience)
                else Extracted(value=None, status=FieldStatus.not_found)
            )
            comparisons.append(
                compare_field(
                    doc_name,
                    f"experience[{idx}].{sub}",
                    f"experience.{sub}",
                    exp_f,
                    act_f,
                )
            )

    return comparisons


def build_report_markdown(doc_evals: list[DocumentEval]) -> str:
    """Format the complete evaluation markdown report."""
    all_comps = [c for d in doc_evals for c in d.comparisons]
    total_fields = len(all_comps)
    total_correct = sum(1 for c in all_comps if c.outcome == "correct")
    overall_acc = (total_correct / total_fields * 100.0) if total_fields else 0.0

    nf_cases = [c for c in all_comps if c.is_not_found_case]
    nf_correct = sum(1 for c in nf_cases if c.not_found_correct)
    nf_rate = (nf_correct / len(nf_cases) * 100.0) if nf_cases else 100.0

    amb_cases = [c for c in all_comps if c.is_ambiguous_case]
    amb_correct = sum(1 for c in amb_cases if c.ambiguous_correct)

    grounding_rejections = sum(1 for c in all_comps if c.grounding_rejected)

    skills_comps = [c for c in all_comps if c.base_field == "skills" and c.skills_precision is not None]
    avg_skills_p = (
        sum(c.skills_precision for c in skills_comps if c.skills_precision is not None)
        / len(skills_comps)
        * 100.0
        if skills_comps
        else 0.0
    )
    avg_skills_r = (
        sum(c.skills_recall for c in skills_comps if c.skills_recall is not None)
        / len(skills_comps)
        * 100.0
        if skills_comps
        else 0.0
    )

    lines: list[str] = [
        "# Resume Extraction Evaluation Report",
        "",
        "## Summary Metrics",
        "",
        f"- **Documents evaluated**: {len(doc_evals)}",
        f"- **Overall field accuracy**: {total_correct}/{total_fields} ({overall_acc:.1f}%)",
        f"- **`not_found` handled correctly**: {nf_correct}/{len(nf_cases)} ({nf_rate:.1f}%)",
        f"- **Ambiguous cases handled correctly**: {amb_correct}/{len(amb_cases)}",
        f"- **Skills set precision (macro avg)**: {avg_skills_p:.1f}%",
        f"- **Skills set recall (macro avg)**: {avg_skills_r:.1f}%",
        f"- **Grounding check rejections**: {grounding_rejections}",
        "",
        *(
            [
                "> **Note**: The 10 resumes and their expected outputs are synthetic and were written by me, so the "
                "100% figure measures regression on a small controlled set, not real-world accuracy.",
                "",
            ]
            if total_correct == total_fields
            else []
        ),
        "> **Evaluation Note**: Text extraction was switched from line-level `get_text(\"text\", sort=True)` "
        "to block-level `get_text(\"blocks\", sort=True)` after initial evaluation showed `02_two_column_sidebar` "
        "failing on wrapped two-column text. Numbers above reflect runs after that change on the same 10-sample set.",
        "",
        "## Per-Field Accuracy",
        "",
        "| Field | Total | Correct | Missing | Wrong | False Pos | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    by_field: dict[str, list[FieldComparison]] = {}
    for comp in all_comps:
        by_field.setdefault(comp.base_field, []).append(comp)

    for base_field, items in by_field.items():
        n = len(items)
        cor = sum(1 for x in items if x.outcome == "correct")
        mis = sum(1 for x in items if x.outcome == "missing")
        wrg = sum(1 for x in items if x.outcome == "wrong_value")
        fp = sum(1 for x in items if x.outcome == "false_positive")
        acc = (cor / n * 100.0) if n else 0.0
        lines.append(f"| `{base_field}` | {n} | {cor} | {mis} | {wrg} | {fp} | {acc:.1f}% |")

    lines.extend(
        [
            "",
            "## Per-Document Results",
            "",
            "| Document | Pages | Text Source | Correct / Total | Accuracy | Total ms | Error |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for d in doc_evals:
        total_ms = d.processing_ms.get("total", 0.0)
        err_text = d.error or "-"
        lines.append(
            f"| `{d.doc_name}` | {d.pages} | `{d.text_source}` | "
            f"{d.correct_fields}/{d.total_fields} | {d.accuracy * 100.0:.1f}% | "
            f"{total_ms:.1f} | {err_text} |"
        )

    lines.extend(
        [
            "",
            "## Latency by Stage (ms)",
            "",
            "| Stage | Average (ms) | p95 (ms) |",
            "|---|---:|---:|",
        ]
    )
    for stage in ("ingest", "extract", "llm", "validate", "total"):
        vals = [d.processing_ms[stage] for d in doc_evals if stage in d.processing_ms]
        avg_val = (sum(vals) / len(vals)) if vals else 0.0
        p95_val = _percentile_95(vals)
        lines.append(f"| `{stage}` | {avg_val:.1f} | {p95_val:.1f} |")

    failures = [c for c in all_comps if c.outcome != "correct"]
    errored_docs = {d.doc_name for d in doc_evals if d.error}
    lines.extend(["", "## Failures and Why", ""])
    if not failures and not errored_docs:
        lines.append("No field failures recorded across evaluated documents.")
    else:
        for d in doc_evals:
            if d.error:
                lines.append(f"- **`{d.doc_name}`** (pipeline error): {d.error}")
        for f_comp in failures:
            if f_comp.doc_name in errored_docs:
                continue
            lines.append(
                f"- **`{f_comp.doc_name}` -> `{f_comp.field_name}`** "
                f"[{f_comp.outcome}]: {f_comp.cause}"
            )

    lines.append("")
    return "\n".join(lines)


def _error_comparisons(
    doc_name: str,
    expected: ResumeData,
    err_msg: str,
) -> list[FieldComparison]:
    """Count all expected fields of an errored document as missing."""
    comparisons: list[FieldComparison] = []
    cause = f"Pipeline error ({err_msg})"

    def _add(field_name: str, base_field: str, exp_f: Extracted[Any]) -> None:
        comparisons.append(
            FieldComparison(
                doc_name=doc_name,
                field_name=field_name,
                base_field=base_field,
                outcome="missing",
                expected_status=exp_f.status,
                actual_status=FieldStatus.not_found,
                expected_value=exp_f.value,
                actual_value=None,
                cause=cause,
                is_not_found_case=(exp_f.status == FieldStatus.not_found),
                not_found_correct=False,
                is_ambiguous_case=(exp_f.status == FieldStatus.ambiguous),
                ambiguous_correct=False,
                grounding_rejected=False,
                skills_precision=0.0 if base_field == "skills" else None,
                skills_recall=0.0 if base_field == "skills" else None,
            )
        )

    for name in (
        "full_name",
        "email",
        "phone",
        "location",
        "linkedin_url",
        "github_url",
        "skills",
        "projects",
    ):
        _add(name, name, getattr(expected, name))

    for idx, edu in enumerate(expected.education):
        for sub in ("institution", "degree", "start_year", "end_year", "grade"):
            _add(f"education[{idx}].{sub}", f"education.{sub}", getattr(edu, sub))

    for idx, exp in enumerate(expected.experience):
        for sub in ("organization", "role", "start", "end"):
            _add(f"experience[{idx}].{sub}", f"experience.{sub}", getattr(exp, sub))

    return comparisons


def run_evaluation(
    *,
    pdfs_dir: Path = DEFAULT_PDFS_DIR,
    expected_dir: Path = DEFAULT_EXPECTED_DIR,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    cfg: Settings = settings,
    runner_fn: Callable[[str, bytes, Settings], ExtractionResponse] | None = None,
) -> list[DocumentEval]:
    """Run extraction across all sample PDFs, save outputs, and write report.md."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    execute = runner_fn or (lambda fn, content, c: run_extraction(fn, content, cfg=c))

    doc_evals: list[DocumentEval] = []
    for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
        doc_name = pdf_path.stem
        expected_path = expected_dir / f"{doc_name}.json"
        if not expected_path.exists():
            doc_evals.append(
                DocumentEval(
                    doc_name=doc_name,
                    error=f"Missing expected file: {expected_path.name}",
                )
            )
            continue

        expected_data = ResumeData.model_validate_json(
            expected_path.read_text(encoding="utf-8")
        )
        pdf_bytes = pdf_path.read_bytes()

        try:
            response = execute(pdf_path.name, pdf_bytes, cfg)
        except HTTPException as exc:
            err_msg = f"HTTP {exc.status_code}: {exc.detail}"
            doc_evals.append(
                DocumentEval(
                    doc_name=doc_name,
                    comparisons=_error_comparisons(doc_name, expected_data, err_msg),
                    error=err_msg,
                )
            )
            continue
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            doc_evals.append(
                DocumentEval(
                    doc_name=doc_name,
                    comparisons=_error_comparisons(doc_name, expected_data, err_msg),
                    error=err_msg,
                )
            )
            continue

        out_path = outputs_dir / f"{doc_name}.json"
        out_path.write_text(response.model_dump_json(indent=2), encoding="utf-8")

        comparisons = compare_resume_data(doc_name, expected_data, response.data)
        doc_evals.append(
            DocumentEval(
                doc_name=doc_name,
                pages=response.pages,
                text_source=response.text_source,
                comparisons=comparisons,
                processing_ms=response.processing_ms,
            )
        )

    report_md = build_report_markdown(doc_evals)
    report_path.write_text(report_md, encoding="utf-8")
    return doc_evals


def main() -> int:
    if not settings.gemini_api_key:
        print(
            "Error: GEMINI_API_KEY is not set. Add it to .env or environment before running eval.",
            file=sys.stderr,
        )
        return 1

    doc_evals = run_evaluation()
    print(f"Evaluated {len(doc_evals)} documents. Report written to {DEFAULT_REPORT_PATH}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
