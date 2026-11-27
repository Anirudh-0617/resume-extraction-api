"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the Resume Extraction API."""

    gemini_api_key: str
    gemini_model: str
    max_file_size_bytes: int
    max_pages: int
    min_text_chars_per_page: int
    scanned_render_dpi: int
    llm_timeout_seconds: float
    llm_max_retries: int
    log_level: str


def load_settings() -> Settings:
    """Load settings from environment variables with spec defaults."""
    max_mb = _get_int("MAX_FILE_SIZE_MB", 5)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        max_file_size_bytes=max_mb * 1024 * 1024,
        max_pages=_get_int("MAX_PAGES", 10),
        min_text_chars_per_page=_get_int("MIN_TEXT_CHARS_PER_PAGE", 50),
        scanned_render_dpi=_get_int("SCANNED_RENDER_DPI", 200),
        llm_timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", 30.0),
        llm_max_retries=_get_int("LLM_MAX_RETRIES", 2),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


settings = load_settings()
