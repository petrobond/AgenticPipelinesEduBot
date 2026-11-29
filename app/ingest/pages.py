from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from app.logging import get_logger

log = get_logger(__name__)


def _normalize_page(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    result: list[str] = []
    blank = 0
    for line in lines:
        if not line.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        result.append(line)
    return "\n".join(result).strip("\n")


def _pdftotext(pdf_path: Path) -> list[str]:
    proc = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdftotext failed for {pdf_path.name}: {proc.stderr.decode('utf-8', 'replace')[:300]}"
        )
    text = proc.stdout.decode("utf-8", errors="replace")
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return [_normalize_page(page) for page in pages]


def _pymupdf(pdf_path: Path) -> list[str]:
    import fitz  # type: ignore[import-not-found]

    pages: list[str] = []
    with fitz.open(pdf_path) as document:
        for page in document:
            pages.append(_normalize_page(page.get_text("text")))
    return pages


def extract_pages(pdf_path: Path) -> list[str]:
    """Return page texts; index + 1 is the 1-based PDF page number."""
    if shutil.which("pdftotext"):
        return _pdftotext(pdf_path)
    try:
        return _pymupdf(pdf_path)
    except ImportError as exc:  # pragma: no cover - container has poppler-utils
        raise RuntimeError(
            "neither pdftotext nor pymupdf is available; install poppler-utils"
        ) from exc
