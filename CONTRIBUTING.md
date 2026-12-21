# Contributing to Resume Extraction API

A FastAPI service that extracts structured JSON from resume PDFs with verbatim source evidence, explicit field statuses, anti-hallucination grounding checks, and vision OCR fallback.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your own values; never commit .env
uvicorn app.main:app --reload
```

(Adjust the module path if you run the app differently — see the README for the canonical command.)

## Tests

```bash
pytest
```

`pytest.ini` at the repo root holds the test configuration; tests live in `tests/`, evaluation assets in `eval/`, and sample resumes in `samples/`.

## Grounding rules for extraction changes

- Every extracted field must keep its `source_quote` evidence and explicit status (`found`, `not_found`, `ambiguous`, `invalid`).
- Do not weaken the deterministic grounding checks to make a sample pass; fix the extraction instead.
- Add or update a test/sample when you change extraction behaviour, including a scanned-page case if OCR fallback is affected.
- Never commit real resumes with personal data — use anonymised samples only.

## Pull requests

- One logical change per PR; describe the behaviour change and the tests you ran.
- Keep API response-shape changes backward compatible, or call them out clearly in the PR description.
