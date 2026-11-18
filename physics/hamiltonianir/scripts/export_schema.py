#!/usr/bin/env python3
"""Export the IR JSON Schema from the pydantic models (single source of truth).

Usage:
    python scripts/export_schema.py           # write schemas/physical-ir-v0.json
    python scripts/export_schema.py --check   # exit 1 on drift (CI guard)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hamiltonianir.hir.schema import PhysicalSystemDoc  # noqa: E402

SCHEMA_PATH = ROOT / "schemas" / "physical-ir-v0.json"


def canonical_schema_text() -> str:
    schema = PhysicalSystemDoc.model_json_schema()
    return json.dumps(schema, indent=2, sort_keys=True,
                      ensure_ascii=False) + "\n"


def main() -> int:
    text = canonical_schema_text()
    if "--check" in sys.argv:
        current = SCHEMA_PATH.read_text(encoding="utf-8")
        if current != text:
            print("schemas/physical-ir-v0.json is out of date; "
                  "rerun scripts/export_schema.py", file=sys.stderr)
            return 1
        print("schema export in sync")
        return 0
    SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCHEMA_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {SCHEMA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
