from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.logging import get_logger

log = get_logger(__name__)
SOURCE_RE = re.compile(r"^\d{4}\.\d{4,5}(?:\s+p\.\d+)?$")


@dataclass(frozen=True, slots=True)
class TermSense:
    id: str
    description: str
    queries: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TermProfile:
    name: str
    aliases: tuple[str, ...]
    sense_markers: tuple[str, ...]
    primary: str
    hints: tuple[str, ...]
    senses: tuple[TermSense, ...]


def _is_english(value: str) -> bool:
    return bool(value) and all(ord(char) < 128 for char in value)


def validate_catalog(payload: object) -> list[str]:
    """Return schema errors; an empty list means the catalog is usable."""
    if not isinstance(payload, dict):
        return ["root must be a mapping"]
    terms = payload.get("terms")
    if not isinstance(terms, list):
        return ["terms must be a list"]
    errors: list[str] = []
    names: set[str] = set()
    for index, raw in enumerate(terms):
        prefix = f"terms[{index}]"
        if not isinstance(raw, dict):
            errors.append(f"{prefix}: must be a mapping")
            continue
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}: name is required")
        elif name in names:
            errors.append(f"{prefix}: duplicate name {name!r}")
        else:
            names.add(name)
        aliases = raw.get("aliases")
        if not isinstance(aliases, list) or not aliases or not all(
            isinstance(item, str) and item.strip() for item in aliases
        ):
            errors.append(f"{prefix}: aliases must be a non-empty list of strings")
        markers = raw.get("sense_markers")
        if not isinstance(markers, list) or not markers or not all(
            isinstance(item, str) and item.strip() for item in markers
        ):
            errors.append(f"{prefix}: sense_markers must be a non-empty list of strings")
        primary = raw.get("primary")
        if not isinstance(primary, str) or not _is_english(primary):
            errors.append(f"{prefix}: primary must be an English string")
        hints = raw.get("hints")
        if not isinstance(hints, list) or not hints or not all(
            isinstance(item, str) and _is_english(item) for item in hints
        ):
            errors.append(f"{prefix}: hints must be a non-empty list of English strings")
        senses = raw.get("senses")
        if not isinstance(senses, list) or not senses:
            errors.append(f"{prefix}: senses must be a non-empty list")
            continue
        seen_ids: set[str] = set()
        for sense_index, sense in enumerate(senses):
            sense_prefix = f"{prefix}.senses[{sense_index}]"
            if not isinstance(sense, dict):
                errors.append(f"{sense_prefix}: must be a mapping")
                continue
            sense_id = sense.get("id")
            if not isinstance(sense_id, str) or not sense_id.strip():
                errors.append(f"{sense_prefix}: id is required")
            elif sense_id in seen_ids:
                errors.append(f"{sense_prefix}: duplicate id {sense_id!r}")
            else:
                seen_ids.add(sense_id)
            if not isinstance(sense.get("description"), str) or not sense["description"].strip():
                errors.append(f"{sense_prefix}: description is required")
            queries = sense.get("queries")
            if not isinstance(queries, list) or not queries or not all(
                isinstance(item, str) and _is_english(item) for item in queries
            ):
                errors.append(f"{sense_prefix}: queries must be English strings")
            sources = sense.get("sources")
            if not isinstance(sources, list) or not sources or not all(
                isinstance(item, str) and SOURCE_RE.match(item.strip()) for item in sources
            ):
                errors.append(f"{sense_prefix}: sources must look like '2607.02882 p.3'")
    return errors

class TermCatalog:
    """Curated term senses loaded from YAML; safe to use when the file is absent."""

    def __init__(self, profiles: list[TermProfile] | None = None) -> None:
        self.profiles: dict[str, TermProfile] = {
            profile.name: profile for profile in profiles or []
        }
        aliases: list[tuple[str, TermProfile]] = []
        for profile in self.profiles.values():
            aliases.extend((alias.lower(), profile) for alias in profile.aliases)
        self._aliases = sorted(aliases, key=lambda item: len(item[0]), reverse=True)

    @classmethod
    def load(cls, path: Path) -> TermCatalog:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            log.warning("term_catalog_missing", path=str(path))
            return cls()
        except yaml.YAMLError as exc:
            log.warning("term_catalog_yaml_error", path=str(path), error=str(exc)[:200])
            return cls()
        errors = validate_catalog(payload)
        if errors:
            log.warning("term_catalog_invalid", path=str(path), errors=errors[:5])
            return cls()
        profiles: list[TermProfile] = []
        for raw in payload["terms"]:
            senses = tuple(
                TermSense(
                    id=str(sense["id"]),
                    description=str(sense["description"]),
                    queries=tuple(str(item) for item in sense["queries"]),
                    sources=tuple(str(item) for item in sense["sources"]),
                )
                for sense in raw["senses"]
            )
            profiles.append(
                TermProfile(
                    name=str(raw["name"]),
                    aliases=tuple(str(item).lower() for item in raw["aliases"]),
                    sense_markers=tuple(str(item).lower() for item in raw["sense_markers"]),
                    primary=str(raw["primary"]),
                    hints=tuple(str(item) for item in raw["hints"]),
                    senses=senses,
                )
            )
        return cls(profiles)

    def __len__(self) -> int:
        return len(self.profiles)

    def get(self, name: str) -> TermProfile | None:
        return self.profiles.get(name)

    def senses(self, name: str) -> list[TermSense]:
        profile = self.get(name)
        return list(profile.senses) if profile else []

    def detect(self, question: str) -> TermProfile | None:
        value = " ".join(question.lower().split())
        if not value:
            return None
        for alias, profile in self._aliases:
            if alias in value and any(marker in value for marker in profile.sense_markers):
                return profile
        return None

