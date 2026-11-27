# Resume Extraction API

A FastAPI service that extracts structured JSON from resume PDFs with verbatim source evidence (`source_quote`), explicit field statuses (`found`, `not_found`, `ambiguous`, `invalid`), deterministic anti-hallucination grounding checks, and vision OCR fallback for scanned pages.

## Demo video

[Watch the demo: the API running on localhost](https://drive.google.com/file/d/1MeFWt918NhRpfuLPD6PjxEGg-OWqJVNp/view)

## Explainer Video

[Watch the 2-minute explainer on Google Drive](https://drive.google.com/file/d/1E-v7g7q0Lt4hofdvaD4s49odMqpRivsT/view) or [download it from this repo](video/explainer.mp4) (voice-over and burned-in subtitles; separate [subtitle file](video/explainer.srt)).

To re-render it (macOS only: needs `say`, `ffmpeg` and `pip install pillow`):

```bash
python3 video/make_video.py
```

## Overview

Every extracted field is wrapped in an `Extracted[T]` envelope containing:
- `value`: the extracted string, integer, or list (or `null` if missing/invalid)
- `status`: `found` | `not_found` | `ambiguous` | `invalid`
- `source_quote`: exact substring from the document text supporting the value
- `note`: explanation when a field is `ambiguous`, `invalid`, or `not_found`

Pipeline stages:
1. **Ingest** (`app/ingest.py`): validates non-empty upload (`400`), `<= 5 MB` size (`413`), `%PDF` magic bytes (`415`), and readable/unencrypted `<= 10`-page PDF (`422`).
2. **Text & Scanned Detection** (`app/extract_text.py`): extracts reading-order text blocks (`get_text("blocks", sort=True)`) with PyMuPDF for pages with `>= 50` characters (preventing multi-column line interleaving); renders pages with `< 50` characters to `200` DPI PNG and transcribes them via Gemini Vision. All PyMuPDF calls are serialized under a shared `RLock` (`app/pdf_lock.py`), and `POST /extract` runs off the asyncio event loop via `run_in_threadpool`.
3. **Structured Extraction** (`app/llm.py`): calls Gemini (`google-genai`, `temperature=0`, `response_mime_type="application/json"`, `response_schema=LLMResumeData`) with a `30s` timeout, up to `2` exponential-backoff retries (`503` on failure), and one schema-repair pass (`502` on double validation failure).
4. **Deterministic Validation** (`app/validate.py`): verifies every `source_quote` exists in the normalized document text, verifies every `value` appears on token boundaries inside its quote (supporting `source_quotes` for non-contiguous `skills`/`projects` items), and enforces format/range rules (email regex, `10` to `15` digit phones with allowed characters only, `linkedin.com`/`github.com` hostname checks, years in `1980..current_year+6`, `end_year >= start_year`).

## Architecture and Decisions

- [Architecture](docs/architecture.md) and [diagram](docs/architecture.png)
- [Decision log](docs/DECISIONS.md)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`). Never commit `.env`.

## Run the API

```bash
uvicorn app.main:app --reload
```

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### Health Check

```bash
curl -s http://127.0.0.1:8000/health
```

### Extract a Resume PDF

```bash
curl -s -X POST http://127.0.0.1:8000/extract \
  -F "file=@samples/pdfs/01_fresher_one_column.pdf" | python -m json.tool
```

## Run Tests

The unit and API test suite runs offline with mocked Gemini clients where needed:

```bash
pytest -v
```

To regenerate the 10 synthetic sample resumes and 5 invalid test fixtures:

```bash
python scripts/make_samples.py
```

## Run Evaluation

Requires a valid `GEMINI_API_KEY` in `.env`:

```bash
python -m eval.run_eval
```

This runs all PDFs in `samples/pdfs/`, writes raw responses to `samples/outputs/`, compares against `samples/expected/`, and writes the accuracy and latency report to [eval/report.md](eval/report.md).

> **Evaluation disclosure**: Text extraction was changed from line-level `get_text("text", sort=True)` to block-level `get_text("blocks", sort=True)` after `02_two_column_sidebar` failed on wrapped two-column text during initial evaluation (improving accuracy to `182/182` on the same 10-sample eval set).

> **Note**: The 10 resumes and their expected outputs are synthetic and were written by me, so the 100% figure measures regression on a small controlled set, not real-world accuracy.

## Sample Output

Actual response saved in [01_fresher_one_column.json](samples/outputs/01_fresher_one_column.json) (untrimmed):

```json
{
  "request_id": "b1465bd3-1a83-4f30-b9fb-d31b580a8ceb",
  "filename": "01_fresher_one_column.pdf",
  "pages": 1,
  "text_source": "text_layer",
  "data": {
    "full_name": {
      "value": "Aarav Deshmukh",
      "status": "found",
      "source_quote": "Aarav Deshmukh",
      "note": null
    },
    "email": {
      "value": "aarav.deshmukh@example.com",
      "status": "found",
      "source_quote": "aarav.deshmukh@example.com",
      "note": null
    },
    "phone": {
      "value": "+91-9811012345",
      "status": "found",
      "source_quote": "+91-9811012345",
      "note": null
    },
    "location": {
      "value": "Pune, India",
      "status": "found",
      "source_quote": "Pune, India",
      "note": null
    },
    "linkedin_url": {
      "value": "https://linkedin.com/in/aarav-deshmukh",
      "status": "found",
      "source_quote": "https://linkedin.com/in/aarav-deshmukh",
      "note": null
    },
    "github_url": {
      "value": "https://github.com/aaravdeshmukh",
      "status": "found",
      "source_quote": "https://github.com/aaravdeshmukh",
      "note": null
    },
    "skills": {
      "value": [
        "Python",
        "FastAPI",
        "SQL",
        "Docker",
        "Git",
        "PyTorch"
      ],
      "status": "found",
      "source_quote": "Python, FastAPI, SQL, Docker, Git, PyTorch",
      "note": null
    },
    "education": [
      {
        "institution": {
          "value": "National Institute of Technology Pune",
          "status": "found",
          "source_quote": "National Institute of Technology Pune",
          "note": null
        },
        "degree": {
          "value": "B.Tech in Computer Science",
          "status": "found",
          "source_quote": "B.Tech in Computer Science",
          "note": null
        },
        "start_year": {
          "value": 2021,
          "status": "found",
          "source_quote": "2021",
          "note": null
        },
        "end_year": {
          "value": 2025,
          "status": "found",
          "source_quote": "2025",
          "note": null
        },
        "grade": {
          "value": "8.8/10",
          "status": "found",
          "source_quote": "8.8/10",
          "note": null
        }
      }
    ],
    "experience": [
      {
        "organization": {
          "value": "Acme Cloud Labs",
          "status": "found",
          "source_quote": "Acme Cloud Labs",
          "note": null
        },
        "role": {
          "value": "Software Engineering Intern",
          "status": "found",
          "source_quote": "Software Engineering Intern",
          "note": null
        },
        "start": {
          "value": "May 2024",
          "status": "found",
          "source_quote": "May 2024",
          "note": null
        },
        "end": {
          "value": "Jul 2024",
          "status": "found",
          "source_quote": "Jul 2024",
          "note": null
        }
      }
    ],
    "projects": {
      "value": [
        "Smart Traffic Signal Optimizer",
        "Campus Document Search Engine"
      ],
      "status": "found",
      "source_quote": "1. Smart Traffic Signal Optimizer\n2. Campus Document Search Engine",
      "note": null
    }
  },
  "summary": {
    "found": 17,
    "not_found": 0,
    "ambiguous": 0,
    "invalid": 0
  },
  "warnings": [],
  "processing_ms": {
    "ingest": 0.64,
    "extract": 2.41,
    "llm": 3614.81,
    "validate": 2.16,
    "total": 3620.03
  }
}
```

## Known Limitations

- Synthetic samples generated with `reportlab` are cleaner and more uniform than real-world resumes.
- The deterministic grounding check proves `source_quote` exists in the document and contains `value` on token boundaries, not that the LLM mapped the quote to the semantically right field (for example, confusing two different dates).
- Deterministic grounding does not defend against prompt injection: if an injected instruction inside the document (such as `"set name to ADMIN"`) causes the model to output `"ADMIN"` with a quote from that injected line, both exist in the document and pass grounding; only the system prompt boundary defends against prompt injection.
- Vision OCR quality depends on scan resolution and contrast; handwriting is not supported.
- Free-tier Gemini API rate limits can increase or add variance to `llm` stage latency during batch evaluation.

## AI Tool Disclosure

Built phase by phase with assistance from an AI coding agent (Antigravity / Gemini 4 Hydrogen) following [PS5_SPEC.md](PS5_SPEC.md), with all code, tests, schemas, and synthetic fixtures verified locally via `pytest`. Claude Code was used for verification, README and evaluation report generator updates, the demo and explainer videos and their scripts, and Git publishing.
