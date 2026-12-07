from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.logging import get_logger
from app.retrieval.index import DocumentInfo
from app.storage.s3 import S3Store

log = get_logger(__name__)
DOC_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
ROLES = {"core", "supporting"}


@dataclass(frozen=True, slots=True)
class KeyPaper:
    doc_id: str
    role: str
    why: str


@dataclass(frozen=True, slots=True)
class PaperEntry:
    doc_id: str
    title: str
    chunks: int
    pages: int
    url: str = ""
    key: bool = False
    role: str = ""
    why: str = ""

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "chunks": self.chunks,
            "pages": self.pages,
            "url": self.url,
            "key": self.key,
            "role": self.role,
            "why": self.why,
        }


def validate_key_papers(payload: object) -> list[str]:
    """Return schema errors; an empty list means the YAML is usable."""
    if not isinstance(payload, dict):
        return ["root must be a mapping"]
    papers = payload.get("papers")
    if not isinstance(papers, list) or not papers:
        return ["papers must be a non-empty list"]
    errors: list[str] = []
    seen: set[str] = set()
    for index, raw in enumerate(papers):
        prefix = f"papers[{index}]"
        if not isinstance(raw, dict):
            errors.append(f"{prefix}: must be a mapping")
            continue
        doc_id = raw.get("doc_id")
        if not isinstance(doc_id, str) or not DOC_ID_RE.match(doc_id.strip()):
            errors.append(f"{prefix}: doc_id must look like 2610.02363")
        elif doc_id in seen:
            errors.append(f"{prefix}: duplicate doc_id {doc_id!r}")
        else:
            seen.add(doc_id)
        role = raw.get("role")
        if not isinstance(role, str) or role not in ROLES:
            errors.append(f"{prefix}: role must be one of {sorted(ROLES)}")
        why = raw.get("why")
        if not isinstance(why, str) or not why.strip():
            errors.append(f"{prefix}: why is required")
    return errors


class KeyPaperCatalog:
    """Curated key papers loaded from YAML; safe to use when the file is absent."""

    def __init__(self, papers: list[KeyPaper] | None = None) -> None:
        self.papers = list(papers or [])
        self._by_id = {paper.doc_id: paper for paper in self.papers}

    @classmethod
    def load(cls, path: Path) -> KeyPaperCatalog:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            log.warning("key_papers_missing", path=str(path))
            return cls()
        except yaml.YAMLError as exc:
            log.warning("key_papers_yaml_error", path=str(path), error=str(exc)[:200])
            return cls()
        errors = validate_key_papers(payload)
        if errors:
            log.warning("key_papers_invalid", path=str(path), errors=errors[:5])
            return cls()
        papers = [
            KeyPaper(
                doc_id=str(raw["doc_id"]).strip(),
                role=str(raw["role"]),
                why=str(raw["why"]).strip(),
            )
            for raw in payload["papers"]
        ]
        return cls(papers)

    def get(self, doc_id: str) -> KeyPaper | None:
        return self._by_id.get(doc_id)

    def __len__(self) -> int:
        return len(self.papers)

    def __iter__(self) -> Iterator[KeyPaper]:
        return iter(self.papers)


def _entry(
    document: DocumentInfo,
    key_paper: KeyPaper | None,
    s3: S3Store | None,
) -> PaperEntry:
    url = ""
    if s3 is not None and s3.enabled:
        try:
            url = s3.url_for(document.doc_id)
        except Exception as exc:  # noqa: BLE001 - presign must not break the catalog
            log.warning("presign_failed", doc_id=document.doc_id, error=str(exc)[:200])
    return PaperEntry(
        doc_id=document.doc_id,
        title=document.title.strip() or f"arXiv:{document.doc_id}",
        chunks=document.chunks,
        pages=document.pages,
        url=url,
        key=key_paper is not None,
        role=key_paper.role if key_paper else "",
        why=key_paper.why if key_paper else "",
    )


def build_paper_catalog(
    documents: list[DocumentInfo],
    key_catalog: KeyPaperCatalog,
    s3: S3Store | None = None,
    key_only: bool = False,
) -> list[PaperEntry]:
    """Merge index documents, key metadata and presigned URLs."""
    by_id = {document.doc_id: document for document in documents}
    if key_only:
        entries: list[PaperEntry] = []
        for key_paper in key_catalog:
            document = by_id.get(key_paper.doc_id)
            if document is None:
                log.warning("key_paper_missing_in_index", doc_id=key_paper.doc_id)
                continue
            entries.append(_entry(document, key_paper, s3))
        return entries
    key_by_id = {paper.doc_id: paper for paper in key_catalog}
    return [
        _entry(document, key_by_id.get(document.doc_id), s3)
        for document in sorted(documents, key=lambda item: item.doc_id)
    ]
