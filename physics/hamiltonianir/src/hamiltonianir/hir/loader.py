"""Loading pipeline: file/text/dict -> validated PhysicalSystemDoc."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from hamiltonianir.errors import SchemaError
from hamiltonianir.hir.schema import PhysicalSystemDoc

SUPPORTED_VERSIONS = ("0.1", "0.2")  # 0.2: ADR-005 tables, per-particle LJ


def parse_doc(obj: object) -> PhysicalSystemDoc:
    """Validate a raw mapping into a PhysicalSystemDoc.

    Deterministic errors: unsupported schema_version -> HI-SCH-002;
    any structural pydantic failure -> HI-SCH-001; semantic checks raise
    their own codes (see docs/semantics.md).
    """
    if not isinstance(obj, dict):
        raise SchemaError(
            f"IR document must be a mapping, got {type(obj).__name__}",
            code="HI-SCH-001")
    version = obj.get("schema_version")
    if version not in SUPPORTED_VERSIONS:
        raise SchemaError(
            f"unsupported schema_version {version!r}; supported: "
            f"{list(SUPPORTED_VERSIONS)}",
            code="HI-SCH-002")
    try:
        return PhysicalSystemDoc.model_validate(obj)
    except ValidationError as exc:
        raise SchemaError(f"schema validation failed:\n{exc}",
                          code="HI-SCH-001") from exc


def doc_from_yaml(text: str) -> PhysicalSystemDoc:
    return parse_doc(yaml.safe_load(text))


def doc_from_json(text: str) -> PhysicalSystemDoc:
    return parse_doc(json.loads(text))


def load_doc(path: str | Path) -> PhysicalSystemDoc:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        return doc_from_yaml(text)
    return doc_from_json(text)
