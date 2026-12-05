#!/usr/bin/env python3
"""B2-0: record uniform_1d compile plans and exported handles."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

import cuequivariance as cue
import cuequivariance_jax as cuex
from cuequivariance_ops_jax._uniform_1d import library


ARRAY_NAMES = (
    "batch_sizes",
    "buffer_batch_dim",
    "buffer_num_segments",
    "buffer_segments_dim",
    "index_configuration",
    "index_extent",
    "buffer_dtype",
    "operation_num_operands",
    "operation_buffers",
    "operation_num_paths",
    "operation_start_indices",
    "operation_start_coeffs",
    "path_indices",
    "path_coefficients",
)


def dist_file(dist_name: str, relative: str) -> str:
    path = importlib.metadata.distribution(dist_name).locate_file(relative)
    path = str(Path(path).resolve())
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def library_paths() -> tuple[list[str], str]:
    preload = [
        dist_file("nvidia-cuda-nvrtc-cu12", "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"),
        dist_file("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublasLt.so.12"),
        dist_file("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublas.so.12"),
        dist_file("cuequivariance-ops-cu12", "cuequivariance_ops/lib/libcue_ops.so"),
    ]
    ops_jax = dist_file(
        "cuequivariance-ops-jax-cu12", "cuequivariance_ops_jax/lib/libcue_ops_jax.so"
    )
    return preload, ops_jax


def copy_i64(pointer: ctypes.c_void_p, length: int) -> list[int]:
    if length == 0:
        return []
    if not pointer:
        raise ValueError("null array pointer with nonzero length")
    values = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int64))
    return [int(values[i]) for i in range(length)]


def record_plans() -> tuple[list[dict], object, object]:
    original = library.compile_uniform_1d_ctypes
    plans: list[dict] = []

    def wrapped(*args):
        if len(args) != 35:
            raise RuntimeError(f"compile_uniform_1d_ctypes: expected 35 args, got {len(args)}")
        name = args[0].decode("utf-8") if isinstance(args[0], bytes) else str(args[0])
        scalars = [int(x) for x in args[1:6]]
        arrays = {}
        offset = 6
        for array_name in ARRAY_NAMES:
            length = int(args[offset + 1])
            arrays[array_name] = copy_i64(args[offset], length)
            offset += 2
        tail = int(args[34])
        handle = int(original(*args))
        plans.append(
            {
                "name": name,
                "scalars": scalars,
                "arrays": arrays,
                "tail": tail,
                "handle_at_export": handle,
            }
        )
        print(f"recorded plan {len(plans)}: name={name} handle={handle}", flush=True)
        return handle

    library.compile_uniform_1d_ctypes = wrapped
    return plans, original, wrapped


def write_text_plans(path: Path, preload: list[str], ops_jax: str, plans: list[dict]) -> None:
    lines = ["CUEQ_B2_0 1"]
    lines.extend(f"PRELOAD {p}" for p in preload)
    lines.append(f"OPS_JAX {ops_jax}")
    for plan in plans:
        scalars = plan["scalars"]
        lines.append(
            "PLAN {} {} {} {} {} {} {} {} {}".format(
                plan["name"],
                *scalars,
                plan["tail"],
                plan["handle_at_export"],
                len(ARRAY_NAMES),
            )
        )
        for array_name in ARRAY_NAMES:
            values = plan["arrays"][array_name]
            lines.append(
                "ARRAY {} {} {}".format(array_name, len(values), " ".join(map(str, values)))
            )
        lines.append("END_PLAN")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--capacity", type=int, default=15837)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if jax.default_backend() not in {"cuda", "gpu"}:
        raise RuntimeError(f"B2-0 requires CUDA, got {jax.default_backend()}")

    node_irreps = cue.Irreps(cue.O3, "32x0e + 32x1o")
    edge_irreps = cue.Irreps(cue.O3, "0e + 1o + 2e")
    output_filter = cue.Irreps(cue.O3, "32x0e + 32x1o")
    descriptor = cue.descriptors.channelwise_tensor_product(
        node_irreps, edge_irreps, output_filter
    )
    polynomial = descriptor.polynomial.squeeze_modes().flatten_coefficient_modes()

    n_atoms = 306
    capacity = args.capacity
    rng = np.random.default_rng(0)
    weights = jnp.asarray(rng.standard_normal((capacity, polynomial.inputs[0].size)), dtype=jnp.float32)
    nodes = jnp.asarray(rng.standard_normal((n_atoms, polynomial.inputs[1].size)), dtype=jnp.float32)
    edges = jnp.asarray(rng.standard_normal((capacity, polynomial.inputs[2].size)), dtype=jnp.float32)
    senders = jnp.asarray(rng.integers(0, n_atoms, size=capacity), dtype=jnp.int32)
    receivers = jnp.asarray(rng.integers(0, n_atoms, size=capacity), dtype=jnp.int32)

    def fn(w, x, y, sender, receiver):
        [result] = cuex.segmented_polynomial(
            polynomial,
            [w, x, y],
            [jax.ShapeDtypeStruct((n_atoms, polynomial.outputs[0].size), jnp.float32)],
            [None, sender, None, receiver],
            method="uniform_1d",
            options={"math_dtype": "float32"},
            name="b2_0_channelwise_tensor_product",
        )
        return jnp.sum(result)

    plans, original, _wrapped = record_plans()
    started = time.perf_counter()
    try:
        lowered = jax.jit(fn).lower(weights, nodes, edges, senders, receivers)
    finally:
        library.compile_uniform_1d_ctypes = original
    lower_seconds = time.perf_counter() - started
    if not plans:
        raise RuntimeError("lowering did not call compile_uniform_1d_ctypes")
    if library.compile_uniform_1d_ctypes is not original:
        raise RuntimeError("failed to restore compile_uniform_1d_ctypes")

    text = lowered.as_text()
    (out / "model.mlir").write_text(text)
    preload, ops_jax = library_paths()
    payload = {
        "format": "molink.cueq.b2-0/1",
        "capacity": capacity,
        "n_atoms": n_atoms,
        "lower_seconds": lower_seconds,
        "preload": preload,
        "ops_jax": ops_jax,
        "plans": plans,
        "versions": {
            "jax": jax.__version__,
            "cuequivariance": cue.__version__,
            "cuequivariance_jax": cuex.__version__,
        },
    }
    (out / "plans.json").write_text(json.dumps(payload, indent=2))
    write_text_plans(out / "plans.txt", preload, ops_jax, plans)
    handles = [p["handle_at_export"] for p in plans]
    print(
        json.dumps(
            {
                "out": str(out),
                "plans": len(plans),
                "handles": handles,
                "lower_seconds": lower_seconds,
                "custom_call_uniform_1d_cuda": text.count("stablehlo.custom_call @uniform_1d_cuda"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
