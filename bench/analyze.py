#!/usr/bin/env python3
"""nsys report analyzer (CONSTRUCTION_PLAN P0.4).

Parses `nsys export --type sqlite report.nsys-rep` output and emits a uniform
timeline JSON: per-NVTX-range durations, sync-API counts, memcpy volume by
direction, top kernels. Queries are written against the nsys sqlite schema
and fail soft (missing table => warning) so schema drift across Nsight
versions is visible, not fatal.

Usage:
  nsys profile -o rep --trace=cuda,nvtx python bench/run.py ...
  nsys export --type sqlite rep.nsys-rep
  python bench/analyze.py rep.sqlite --out runs/analysis.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys

SYNC_API_NAMES = (
    "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize",
    "cudaStreamWaitEvent", "cuCtxSynchronize", "cudaMemcpy", "cudaMemcpyAsync",
)

MEMCPY_KINDS = {
    1: "H2D", 2: "D2H", 3: "HtoA", 4: "AtoH", 8: "D2D", 9: "DtoA", 10: "AtoD",
}


def _tables(con: sqlite3.Connection) -> set:
    rows = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {r[0] for r in rows}


def _string_lookup(con: sqlite3.Connection) -> dict:
    try:
        rows = con.execute("SELECT id, value FROM StringIds").fetchall()
        return dict(rows)
    except sqlite3.Error:
        return {}


def _safe(con, sql, params=()):
    try:
        return con.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        print(f"  [warn] query failed ({exc})", file=sys.stderr)
        return None


def analyze(sqlite_path: str) -> dict:
    con = sqlite3.connect(sqlite_path)
    have = _tables(con)
    strings = _string_lookup(con)
    out = {"source": sqlite_path, "warnings": []}
    if not have:
        out["warnings"].append("no tables found — is this an nsys sqlite export?")
        return out

    # ---- NVTX ranges (our instrumentation) ---------------------------------
    if "NVTX_EVENTS" in have:
        rows = _safe(con, "SELECT text, start, end FROM NVTX_EVENTS WHERE end IS NOT NULL")
        ranges = {}
        for text, start, end in rows or []:
            d = ranges.setdefault(text, {"count": 0, "total_us": 0.0})
            d["count"] += 1
            d["total_us"] += (end - start) / 1e3
        out["nvtx_ranges"] = {k: v for k, v in sorted(ranges.items())}

    # ---- kernels ------------------------------------------------------------
    if "CUPTI_ACTIVITY_KIND_KERNEL" in have:
        rows = _safe(con,
            "SELECT s.value, COUNT(*), SUM(k.end - k.start) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id "
            "GROUP BY s.value ORDER BY SUM(k.end - k.start) DESC LIMIT 20")
        out["top_kernels"] = [
            {"name": name or "<unknown>", "count": c, "total_us": (t or 0) / 1e3}
            for name, c, t in rows or []
        ]

    # ---- memcpy volume ------------------------------------------------------
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in have:
        rows = _safe(con, "SELECT copyKind, COUNT(*), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind")
        out["memcpy"] = {
            MEMCPY_KINDS.get(int(k), f"kind_{k}"): {"count": c, "bytes": int(b or 0)}
            for k, c, b in rows or []
        }

    # ---- sync-ish API counts ------------------------------------------------
    runtime_tables = [t for t in have if t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUDA_API_RUNTIME")]
    if runtime_tables:
        tbl = runtime_tables[0]
        # newer nsys: nameId -> StringIds; older: cbid only (unmapped => warn)
        col_probe = _safe(con, f"SELECT * FROM {tbl} LIMIT 1")
        if col_probe and "nameId" in [d[0] for d in con.execute(f"SELECT * FROM {tbl} LIMIT 1").description]:
            rows = _safe(con,
                f"SELECT s.value, COUNT(*) FROM {tbl} r LEFT JOIN StringIds s ON r.nameId = s.id "
                "GROUP BY s.value ORDER BY COUNT(*) DESC LIMIT 50")
            api = {name or "<unknown>": c for name, c in rows or []}
            out["api_calls"] = api
            out["sync_api_counts"] = {k: v for k, v in api.items() if k in SYNC_API_NAMES}
        else:
            out["warnings"].append(
                f"{tbl} lacks nameId; cbid->name mapping not implemented (TODO on cluster)")

    # ---- heuristic: ranking of "suspicious" costs ---------------------------
    suspicious = {}
    for rng, d in (out.get("nvtx_ranges") or {}).items():
        suspicious[rng] = d["total_us"]
    out["ranking_us"] = dict(sorted(suspicious.items(), key=lambda kv: -kv[1]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sqlite", help="nsys sqlite export path")
    ap.add_argument("--out", default=None, help="output JSON (default: <input>.analysis.json)")
    args = ap.parse_args(argv)
    result = analyze(args.sqlite)
    out_path = args.out or (args.sqlite + ".analysis.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {out_path}")
    if result.get("ranking_us"):
        print("top NVTX ranges (us):")
        for name, us in list(result["ranking_us"].items())[:10]:
            print(f"  {us:>12.1f}  {name}")
    if result.get("sync_api_counts"):
        print("sync API counts:", result["sync_api_counts"])
    for w in result.get("warnings", []):
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
