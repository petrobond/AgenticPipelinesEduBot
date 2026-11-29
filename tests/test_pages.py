from __future__ import annotations

from pathlib import Path

from app.ingest import pages


class FakeResult:
    returncode = 0
    stdout = b"first page text\fsecond page text\f"
    stderr = b""


def test_pdftotext_uses_reading_order(monkeypatch, tmp_path: Path) -> None:
    captured: dict = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        return FakeResult()

    monkeypatch.setattr(pages.subprocess, "run", fake_run)
    monkeypatch.setattr(pages.shutil, "which", lambda name: "/usr/bin/pdftotext")
    result = pages.extract_pages(tmp_path / "x.pdf")
    assert "-layout" not in captured["args"]
    assert result == ["first page text", "second page text"]
