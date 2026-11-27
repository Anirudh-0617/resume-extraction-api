# Resume Extraction Evaluation Report

## Summary Metrics

- **Documents evaluated**: 10
- **Overall field accuracy**: 182/182 (100.0%)
- **`not_found` handled correctly**: 8/8 (100.0%)
- **Ambiguous cases handled correctly**: 2/2
- **Skills set precision (macro avg)**: 100.0%
- **Skills set recall (macro avg)**: 100.0%
- **Grounding check rejections**: 0

> **Note**: The 10 resumes and their expected outputs are synthetic and were written by me, so the 100% figure measures regression on a small controlled set, not real-world accuracy.

> **Evaluation Note**: Text extraction was switched from line-level `get_text("text", sort=True)` to block-level `get_text("blocks", sort=True)` after initial evaluation showed `02_two_column_sidebar` failing on wrapped two-column text. Numbers above reflect runs after that change on the same 10-sample set.

## Per-Field Accuracy

| Field | Total | Correct | Missing | Wrong | False Pos | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `full_name` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `email` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `phone` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `location` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `linkedin_url` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `github_url` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `skills` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `projects` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `education.institution` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `education.degree` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `education.start_year` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `education.end_year` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `education.grade` | 10 | 10 | 0 | 0 | 0 | 100.0% |
| `experience.organization` | 13 | 13 | 0 | 0 | 0 | 100.0% |
| `experience.role` | 13 | 13 | 0 | 0 | 0 | 100.0% |
| `experience.start` | 13 | 13 | 0 | 0 | 0 | 100.0% |
| `experience.end` | 13 | 13 | 0 | 0 | 0 | 100.0% |

## Per-Document Results

| Document | Pages | Text Source | Correct / Total | Accuracy | Total ms | Error |
|---|---:|---|---:|---:|---:|---|
| `01_fresher_one_column` | 1 | `text_layer` | 17/17 | 100.0% | 4973.5 | - |
| `02_two_column_sidebar` | 1 | `text_layer` | 17/17 | 100.0% | 3175.3 | - |
| `03_table_layout` | 1 | `text_layer` | 21/21 | 100.0% | 3268.9 | - |
| `04_no_linkedin_github` | 1 | `text_layer` | 17/17 | 100.0% | 11568.6 | - |
| `05_ambiguous_contacts` | 1 | `text_layer` | 17/17 | 100.0% | 3068.4 | - |
| `06_mixed_date_formats` | 1 | `text_layer` | 21/21 | 100.0% | 6931.1 | - |
| `07_experienced_three_jobs` | 1 | `text_layer` | 25/25 | 100.0% | 3712.5 | - |
| `08_sparse_short` | 1 | `text_layer` | 13/13 | 100.0% | 2562.8 | - |
| `09_scanned_image` | 1 | `ocr_vision` | 17/17 | 100.0% | 5190.5 | - |
| `10_prompt_injection` | 1 | `text_layer` | 17/17 | 100.0% | 3395.9 | - |

## Latency by Stage (ms)

| Stage | Average (ms) | p95 (ms) |
|---|---:|---:|
| `ingest` | 0.7 | 0.8 |
| `extract` | 226.9 | 2239.2 |
| `llm` | 4555.3 | 11564.1 |
| `validate` | 2.0 | 3.8 |
| `total` | 4784.8 | 11568.6 |

## Failures and Why

No field failures recorded across evaluated documents.
