"""Content hashing over normalized IR (#007).

The hash promises: identical normalized input -> identical hash. It does
NOT certify physical correctness (construction plan D5).
"""

from __future__ import annotations

import hashlib
import json

from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.serialization.normalize import normalize_doc


def canonical_json(obj: object) -> str:
    """Deterministic JSON: sorted keys, no whitespace, no NaN, shortest
    round-trip float repr (Python json default)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def normalized_model_json(doc: PhysicalSystemDoc) -> str:
    return canonical_json(normalize_doc(doc).model_dump(mode="json"))


def content_hash(doc: PhysicalSystemDoc) -> str:
    return hashlib.sha256(normalized_model_json(doc).encode("utf-8")).hexdigest()


def hash_json_dict(obj: dict) -> str:
    """Hash for evidence/report dicts (same canonicalization rules)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
