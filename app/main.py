"""FastAPI application entrypoint. Contains route definitions only."""

from fastapi import FastAPI, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.ingest import read_upload_bounded
from app.logging_setup import configure_logging
from app.pipeline import run_extraction
from app.schemas import ErrorResponse, ExtractionResponse, HealthResponse

configure_logging()

EXAMPLE_EXTRACTION_RESPONSE = {
    "request_id": "2c8d3b52-4f9b-4e0e-a76c-1234567890ab",
    "filename": "sample_resume.pdf",
    "pages": 1,
    "text_source": "text_layer",
    "data": {
        "full_name": {
            "value": "Aarav Mehta",
            "status": "found",
            "source_quote": "Aarav Mehta",
            "note": None,
        },
        "email": {
            "value": "aarav.mehta@example.com",
            "status": "found",
            "source_quote": "Email: aarav.mehta@example.com",
            "note": None,
        },
        "phone": {
            "value": "+91-9876543210",
            "status": "found",
            "source_quote": "Phone: +91-9876543210",
            "note": None,
        },
        "location": {
            "value": "Bengaluru, India",
            "status": "found",
            "source_quote": "Bengaluru, India",
            "note": None,
        },
        "linkedin_url": {
            "value": None,
            "status": "not_found",
            "source_quote": None,
            "note": "Not present in document",
        },
        "github_url": {
            "value": "https://github.com/aaravmehta",
            "status": "found",
            "source_quote": "https://github.com/aaravmehta",
            "note": None,
        },
        "skills": {
            "value": ["Python", "FastAPI", "PostgreSQL"],
            "status": "found",
            "source_quote": "Skills: Python, FastAPI, PostgreSQL",
            "note": None,
        },
        "education": [
            {
                "institution": {
                    "value": "National Institute of Technology",
                    "status": "found",
                    "source_quote": "National Institute of Technology",
                    "note": None,
                },
                "degree": {
                    "value": "B.Tech in Computer Science",
                    "status": "found",
                    "source_quote": "B.Tech in Computer Science",
                    "note": None,
                },
                "start_year": {
                    "value": 2020,
                    "status": "found",
                    "source_quote": "2020 - 2024",
                    "note": None,
                },
                "end_year": {
                    "value": 2024,
                    "status": "found",
                    "source_quote": "2020 - 2024",
                    "note": None,
                },
                "grade": {
                    "value": "8.7 CGPA",
                    "status": "found",
                    "source_quote": "8.7 CGPA",
                    "note": None,
                },
            }
        ],
        "experience": [],
        "projects": {
            "value": ["Resume Extraction API"],
            "status": "found",
            "source_quote": "Projects: Resume Extraction API",
            "note": None,
        },
    },
    "summary": {"found": 9, "not_found": 1, "ambiguous": 0, "invalid": 0},
    "warnings": [],
    "processing_ms": {
        "ingest": 4.2,
        "extract": 6.1,
        "llm": 840.5,
        "validate": 1.3,
        "total": 852.1,
    },
}

app = FastAPI(
    title="Resume Extraction API",
    description=(
        "Extracts structured resume data from PDF files with verbatim source quotes, "
        "deterministic anti-hallucination grounding checks, and explicit field statuses."
    ),
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Return service health and configured Gemini model name."""
    return HealthResponse(status="ok", model=settings.gemini_model)


@app.post(
    "/extract",
    response_model=ExtractionResponse,
    tags=["extraction"],
    summary="Extract structured fields from a resume PDF",
    description=(
        "Accepts a multipart PDF upload (max 5 MB, max 10 pages), extracts text "
        "(using vision OCR fallback on scanned pages), runs structured Gemini extraction, "
        "and verifies every extracted value against the document text."
    ),
    responses={
        200: {
            "description": "Validated structured extraction output",
            "content": {"application/json": {"example": EXAMPLE_EXTRACTION_RESPONSE}},
        },
        400: {"model": ErrorResponse, "description": "Empty upload"},
        413: {"model": ErrorResponse, "description": "File exceeds 5 MB limit"},
        415: {"model": ErrorResponse, "description": "Uploaded file is not a PDF"},
        422: {
            "model": ErrorResponse,
            "description": "Corrupt, encrypted, or >10-page PDF",
        },
        502: {
            "model": ErrorResponse,
            "description": "Model output failed schema validation twice",
        },
        503: {
            "model": ErrorResponse,
            "description": "Upstream Gemini service unavailable after retries",
        },
    },
)
async def extract_resume(file: UploadFile = File(...)) -> ExtractionResponse:
    """Validate uploaded PDF and run extraction pipeline off the event loop."""
    content = await read_upload_bounded(file, settings.max_file_size_bytes)
    filename = file.filename or "upload.pdf"
    return await run_in_threadpool(run_extraction, filename=filename, content=content)
