from __future__ import annotations

import hashlib
import json
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.logging import get_logger

log = get_logger(__name__)

PDF_URL = "https://arxiv.org/pdf/{doc_id}"
ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "litrag/0.1 (HSE master thesis; +https://github.com/petrobond/AgenticPipelinesEduBot)"
ATOM = "{http://www.w3.org/2005/Atom}"
MIN_PDF_BYTES = 20_000


def load_ids(path: Path) -> list[str]:
    """Read arXiv ids from a text file (one per line, `#` comments allowed)."""
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        if value not in seen:
            seen.add(value)
            ids.append(value)
    return ids


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(index_dir: Path) -> dict:
    path = index_dir / "manifest.json"
    if not path.exists():
        return {"papers": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(index_dir: Path, manifest: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    path = index_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def fetch_titles(ids: list[str], timeout: float = 60.0, batch: int = 10) -> dict[str, str]:
    """Titles from the arXiv Atom API; failures are non-fatal."""
    titles: dict[str, str] = {}
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            try:
                response = client.get(
                    ARXIV_API,
                    params={"id_list": ",".join(chunk), "max_results": len(chunk)},
                )
                response.raise_for_status()
                root = ET.fromstring(response.text)
            except (httpx.HTTPError, ET.ParseError) as exc:
                log.warning("arxiv_metadata_failed", batch=chunk, error=str(exc))
                continue
            for entry in root.findall(f"{ATOM}entry"):
                raw_id = (entry.findtext(f"{ATOM}id") or "").rstrip("/")
                doc_id = raw_id.rsplit("/", 1)[-1]
                doc_id = doc_id.split("v")[0] if doc_id.count(".") == 1 else doc_id
                title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
                if doc_id and title:
                    titles[doc_id] = title
            time.sleep(0.4)
    return titles


def fetch_pdfs(
    ids: list[str],
    source_dir: Path,
    manifest: dict,
    delay: float = 1.0,
    force: bool = False,
    retries: int = 3,
    timeout: float = 90.0,
) -> dict:
    """Download PDFs, verify they are real PDFs, record sha256 in the manifest."""
    source_dir.mkdir(parents=True, exist_ok=True)
    papers = manifest.setdefault("papers", {})
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
        for position, doc_id in enumerate(ids, start=1):
            target = source_dir / f"{doc_id}.pdf"
            known = papers.get(doc_id, {})
            if not force and target.exists() and target.stat().st_size > MIN_PDF_BYTES:
                if not known.get("sha256"):
                    known.update(
                        sha256=sha256_file(target), bytes=target.stat().st_size,
                        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    )
                    papers[doc_id] = known
                papers[doc_id].pop("error", None)
                log.info("pdf_cached", doc_id=doc_id, position=position, total=len(ids))
                continue

            last_error = "unknown error"
            succeeded = False
            for attempt in range(1, retries + 1):
                try:
                    response = client.get(PDF_URL.format(doc_id=doc_id))
                    if response.status_code == 200 and response.content[:5] == b"%PDF-":
                        body = response.content
                        if len(body) < MIN_PDF_BYTES:
                            last_error = f"too small: {len(body)} bytes"
                            break
                        part = target.with_suffix(".pdf.part")
                        part.write_bytes(body)
                        part.replace(target)
                        papers[doc_id] = {
                            "sha256": hashlib.sha256(body).hexdigest(),
                            "bytes": len(body),
                            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        }
                        papers[doc_id].pop("error", None)
                        log.info(
                            "pdf_downloaded", doc_id=doc_id, bytes=len(body),
                            position=position, total=len(ids),
                        )
                        succeeded = True
                        break
                    last_error = f"HTTP {response.status_code}"
                except httpx.HTTPError as exc:
                    last_error = str(exc)
                if attempt < retries:
                    time.sleep(min(2**attempt, 8))
            if not succeeded:
                log.error("pdf_download_failed", doc_id=doc_id, error=last_error)
                papers.setdefault(doc_id, {})["error"] = last_error

            if delay > 0 and position < len(ids):
                time.sleep(delay)

    return manifest
