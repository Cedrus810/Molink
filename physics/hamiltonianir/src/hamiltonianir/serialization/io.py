"""Convenience IO: file -> doc -> system, and canonical dumps."""

from __future__ import annotations

import json
from pathlib import Path

from hamiltonianir.hir import PhysicalSystemDoc, load_doc
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.serialization.hashing import canonical_json
from hamiltonianir.serialization.normalize import normalize_doc


def load_system(path: str | Path) -> tuple[PhysicalSystem, PhysicalSystemDoc]:
    doc = load_doc(path)
    return PhysicalSystem.from_doc(doc), doc


def dump_canonical(doc: PhysicalSystemDoc, path: str | Path) -> None:
    """Write the normalized document as sorted, indented JSON."""
    normalized = normalize_doc(doc)
    text = json.dumps(normalized.model_dump(mode="json"), indent=2,
                      sort_keys=True, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
