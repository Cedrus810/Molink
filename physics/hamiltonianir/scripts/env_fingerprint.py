#!/usr/bin/env python3
"""Write reproducibility/manifest.json (environment fingerprint).
Deterministic: no timestamps — same environment yields the same file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hamiltonianir.runtime.env import environment_fingerprint  # noqa: E402

OUT = ROOT / "reproducibility" / "manifest.json"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fp = environment_fingerprint()
    fp["generated_by"] = "scripts/env_fingerprint.py"
    OUT.write_text(json.dumps(fp, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
