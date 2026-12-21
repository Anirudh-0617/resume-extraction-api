# Security Policy

The Resume Extraction API processes resume PDFs, which contain personal data
(names, emails, phone numbers, work history). Security and privacy reports
are taken seriously, and responsible disclosure is appreciated.

## Reporting a vulnerability

**Please do not open a public issue for security problems**, and never attach
a real person's resume to a report - use a synthetic/redacted PDF that
reproduces the issue.

Report privately through either channel:

1. **GitHub private vulnerability reporting** (preferred):
   <https://github.com/Anirudh-0617/resume-extraction-api/security/advisories/new>
2. **Email**: anirudhannaboina1@gmail.com with subject
   `[security] resume-extraction-api: <short summary>`

Please include:

- What the issue is and its impact (e.g. data exposure, bypass of upload
  validation, denial of service)
- Steps to reproduce, ideally with a minimal synthetic PDF or request
- Affected endpoint(s) / files if known (e.g. `POST /extract`, `app/ingest.py`)
- Any suggested fix

You should receive an acknowledgement within a few days. Please allow a
reasonable window for a fix before any public disclosure; credit will be
given in the fix commit/advisory unless you prefer to stay anonymous.

## Scope

In scope, for example:

- Bypassing ingest validation (file size/page limits, `%PDF` magic-byte and
  encryption checks in `app/ingest.py`)
- Path traversal, arbitrary file read/write, or code execution via crafted PDFs
- Leaking the `GEMINI_API_KEY` or other secrets, or personal data from one
  request appearing in another response or in logs
- Denial of service through crafted documents (decompression/rendering bombs,
  pathological PDFs) beyond the documented limits
- Extraction output that fabricates personal data not present in the source
  document (grounding/`source_quote` bypasses in `app/validate.py`)

Out of scope:

- Vulnerabilities in third-party services themselves (Gemini API, hosting
  platforms) - report those to the provider
- Issues requiring a compromised host or already-leaked credentials
- Volumetric/network-level DoS against a deployment
- Missing hardening headers on a local/demo deployment with no sensitive data

## Handling personal data in this project

- Resumes are processed to produce the extraction response; contributors must
  not commit real resumes, extracted personal data, or API keys to this repo.
  Use the synthetic fixtures under `samples/` and `tests/`.
- Keep `GEMINI_API_KEY` only in your local `.env` (see `.env.example`); never
  commit it. If a key is ever committed, rotate it immediately - deleting the
  file does not remove it from git history.
- When self-hosting, treat uploaded PDFs and extraction results as sensitive:
  serve over HTTPS, restrict who can call the API, and avoid logging document
  contents or extracted fields.

## Supported versions

This is a small open-source project without formal releases; security fixes
are applied to the latest `main`. Please test against current `main` before
reporting.
