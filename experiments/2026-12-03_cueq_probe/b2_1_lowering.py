#!/usr/bin/env python3
"""B2-1: inspect forward and VJP StableHLO custom calls for both arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp

import b1_probe as b1
import b2_0_probe as b2


def parse_custom_calls(text: str):
    lines = [line.strip() for line in text.splitlines() if "stablehlo.custom_call" in line]
    calls = []
    for line in lines:
        target_match = re.search(r"stablehlo\.custom_call @([A-Za-z0-9_]+)", line)
        backend_match = re.search(r"mhlo\.backend_config = (\{[^}]*\})", line)
        handle_match = re.search(r"handle = (-?\d+) : i64", line)
        first_batch_match = re.search(r"first_batch_size = (-?\d+) : i64", line)
        num_indices_match = re.search(r"num_indices = (-?\d+) : i64", line)
        target = target_match.group(1) if target_match else None
        calls.append(
            {
                "target": target,
                "api_version": 1 if target == "uniform_1d_cuda" else None,
                "backend_config": backend_match.group(1) if backend_match else None,
                "handle": int(handle_match.group(1)) if handle_match else None,
                "first_batch_size": int(first_batch_match.group(1)) if first_batch_match else None,
                "num_indices": int(num_indices_match.group(1)) if num_indices_match else None,
                "line": line,
            }
        )
    return calls


def lower_with_plan_record(fn, pos, out_path: Path):
    plans, original, _wrapped = b2.record_plans()
    try:
        lowered = jax.jit(fn).lower(pos)
    finally:
        b2.library.compile_uniform_1d_ctypes = original
    text = lowered.as_text()
    out_path.write_text(text)
    if plans:
        preload, ops_jax = b2.library_paths()
        b2.write_text_plans(out_path.with_suffix(".plans.txt"), preload, ops_jax, plans)
    return {
        "custom_calls": parse_custom_calls(text),
        "compile_plans": [
            {
                "name": plan["name"],
                "handle_at_export": plan["handle_at_export"],
                "scalars": plan["scalars"],
            }
            for plan in plans
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--capacity", type=int, default=15837)
    parser.add_argument("--params", default="experiments/2026-12-03_cueq_probe/params.npz")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params64 = b1.load_params(Path(args.params))
    params32 = b1.cast_params(params64, jnp.float32)
    pos64, box64, symbols = b1.load_water306()
    type_index = jnp.asarray([{"O": 0, "H": 1}[s] for s in symbols], dtype=jnp.int64)
    sender, receiver, mask, directed_count, unordered_count = b1.make_edges(
        pos64, box64, args.capacity
    )
    pos32 = pos64.astype(jnp.float32)
    box32 = box64.astype(jnp.float32)

    result = {
        "capacity": args.capacity,
        "n_atoms": len(symbols),
        "unordered_pairs": unordered_count,
        "directed_edges": directed_count,
        "arms": {},
    }
    for name, method in (("naive32", "naive"), ("cueq32", "uniform_1d")):
        energy = b1.make_energy(
            method, jnp.float32, params32, sender, receiver, mask, type_index, box32
        )
        result["arms"][name] = {
            "forward": lower_with_plan_record(
                energy, pos32, out / f"{name}_forward.mlir"
            ),
            "vjp": lower_with_plan_record(
                jax.grad(energy), pos32, out / f"{name}_vjp.mlir"
            ),
        }

    checks = {
        "naive_forward_no_custom_call": len(result["arms"]["naive32"]["forward"]["custom_calls"]) == 0,
        "naive_vjp_no_custom_call": len(result["arms"]["naive32"]["vjp"]["custom_calls"]) == 0,
        "cueq_forward_only_uniform": [
            call["target"] for call in result["arms"]["cueq32"]["forward"]["custom_calls"]
        ] == ["uniform_1d_cuda"],
        "cueq_vjp_only_uniform": all(
            call["target"] == "uniform_1d_cuda"
            for call in result["arms"]["cueq32"]["vjp"]["custom_calls"]
        ) and len(result["arms"]["cueq32"]["vjp"]["custom_calls"]) > 0,
    }
    result["checks"] = checks
    result["pass"] = all(checks.values())
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
