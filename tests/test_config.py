"""Tests for environment-driven settings in app/config.py."""

import pytest

from app.config import load_settings

ENV_KEYS = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "MAX_FILE_SIZE_MB",
    "MAX_PAGES",
    "MIN_TEXT_CHARS_PER_PAGE",
    "SCANNED_RENDER_DPI",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate each test from the developer's shell and any loaded .env."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_load_settings_defaults() -> None:
    settings = load_settings()

    assert settings.gemini_api_key == ""
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.max_file_size_bytes == 5 * 1024 * 1024
    assert settings.max_pages == 10
    assert settings.min_text_chars_per_page == 50
    assert settings.scanned_render_dpi == 200
    assert settings.llm_timeout_seconds == 30.0
    assert settings.llm_max_retries == 2
    assert settings.log_level == "INFO"


def test_load_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "2")
    monkeypatch.setenv("MAX_PAGES", "3")
    monkeypatch.setenv("MIN_TEXT_CHARS_PER_PAGE", "25")
    monkeypatch.setenv("SCANNED_RENDER_DPI", "150")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "4")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = load_settings()

    assert settings.gemini_model == "gemini-test-model"
    assert settings.max_file_size_bytes == 2 * 1024 * 1024
    assert settings.max_pages == 3
    assert settings.min_text_chars_per_page == 25
    assert settings.scanned_render_dpi == 150
    assert settings.llm_timeout_seconds == 12.5
    assert settings.llm_max_retries == 4
    # Log level is normalised to upper case.
    assert settings.log_level == "DEBUG"


def test_blank_numeric_env_values_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A copied-but-unfilled .env often leaves values blank; those must not
    # crash startup or silently become zero.
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "")
    monkeypatch.setenv("MAX_PAGES", "   ")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "")

    settings = load_settings()

    assert settings.max_file_size_bytes == 5 * 1024 * 1024
    assert settings.max_pages == 10
    assert settings.llm_timeout_seconds == 30.0


def test_invalid_numeric_env_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_PAGES", "ten")

    with pytest.raises(ValueError):
        load_settings()
