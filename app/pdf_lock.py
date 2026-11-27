"""Shared re-entrant lock protecting non-thread-safe PyMuPDF calls."""

import threading

PYMUPDF_LOCK = threading.RLock()
