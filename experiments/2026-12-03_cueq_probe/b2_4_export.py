#!/usr/bin/env python3
"""B2-4: export a donation-compatible cueq energy+force model for the probe module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.lib import xla_client

import b1_probe as b1
import b2_0_probe as b2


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
    type_index = np.array([{"O": 0, "H": 1}[s] for s in symbols], dtype=np.int64)
    sender, receiver, mask, directed_count, unordered_count = b1.make_edges(
        pos64, box64, args.capacity
    )
    pos32 = pos64.astype(np.float32)
    box32 = box64.astype(np.float32)

    energy32 = b1.make_energy(
        "uniform_1d", jnp.float32, params32, sender, receiver, mask, type_index, box32
    )

    def model(pos, pairs, unused_params, forces_in, energy_in):
        e, g = jax.value_and_grad(energy32)(pos)
        return (-g).astype(jnp.float32), e.astype(jnp.float64).reshape(1)

    spec = (
        jax.ShapeDtypeStruct((len(symbols), 3), jnp.float32),
        jax.ShapeDtypeStruct((0, 2), jnp.int32),
        jax.ShapeDtypeStruct((2,), jnp.float32),
        jax.ShapeDtypeStruct((len(symbols), 3), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    plans, original, _wrapped = b2.record_plans()
    try:
        lowered = jax.jit(model, donate_argnums=(3, 4), keep_unused=True).lower(*spec)
    finally:
        b2.library.compile_uniform_1d_ctypes = original
    text = lowered.as_text()
    if text.count("tf.aliasing_output") != 2:
        raise RuntimeError(f"expected 2 aliased outputs, got {text.count('tf.aliasing_output')}")
    if not plans:
        raise RuntimeError("lowering did not record cueq plans")
    (out / "model.mlir").write_text(text)

    opts = xla_client.CompileOptions()
    opts.executable_build_options.num_replicas = 1
    opts.executable_build_options.num_partitions = 1
    (out / "compile_options.pb").write_bytes(opts.SerializeAsString())

    preload, ops_jax = b2.library_paths()
    b2.write_text_plans(out / "plans.txt", preload, ops_jax, plans)

    n_atoms = len(symbols)
    weights = np.array([n_atoms, 0], dtype=np.int32).tobytes() + np.array([0.0, 0.0], dtype=np.float32).tobytes()
    (out / "weights.bin").write_bytes(weights)
    meta = {
        "n_atoms": n_atoms,
        "n_pairs": 0,
        "capacity": args.capacity,
        "unordered_pairs": unordered_count,
        "directed_edges": directed_count,
        "plans": len(plans),
        "handles": [p["handle_at_export"] for p in plans],
        "custom_call_uniform_1d_cuda": text.count("stablehlo.custom_call @uniform_1d_cuda"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    energy64 = b1.make_energy(
        "naive", jnp.float64, params64, sender, receiver, mask, type_index, box64
    )
    e_ref, g_ref = jax.jit(jax.value_and_grad(energy64))(jnp.asarray(pos64))
    energy_naive32 = b1.make_energy(
        "naive", jnp.float32, params32, sender, receiver, mask, type_index, box32
    )
    e_naive, g_naive = jax.jit(jax.value_and_grad(energy_naive32))(jnp.asarray(pos32))
    force_ref = -np.asarray(g_ref, dtype=np.float64)
    force_naive32 = -np.asarray(g_naive, dtype=np.float64)
    np.savez(
        out / "reference.npz",
        pos=pos32,
        energy_ref=np.asarray(e_ref),
        force_ref=force_ref,
        energy_naive32=np.asarray(e_naive),
        force_naive32=force_naive32,
    )
    with (out / "reference.bin").open("wb") as f:
        np.array([n_atoms], dtype=np.int32).tofile(f)
        pos32.astype(np.float32).tofile(f)
        np.array([e_ref], dtype=np.float64).tofile(f)
        force_ref.astype(np.float64).tofile(f)
        np.array([e_naive], dtype=np.float64).tofile(f)
        force_naive32.astype(np.float64).tofile(f)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
