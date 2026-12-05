#!/usr/bin/env python3
"""B1: naive/uniform cuEquivariance forward, VJP, force and equivariance checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

import cuequivariance as cue
import cuequivariance_jax as cuex

from molink.jaxmlp.export import brute_pairs


jax.config.update("jax_enable_x64", True)


RCUT_NM = 0.5
NB = 8
HIDDEN = 16
NODE_IRREPS = cue.Irreps(cue.O3, "32x0e + 32x1o")
EDGE_IRREPS = cue.Irreps(cue.O3, "0e + 1o + 2e")
OUTPUT_FILTER = cue.Irreps(cue.O3, "32x0e + 32x1o")
DESCRIPTOR = cue.descriptors.channelwise_tensor_product(
    NODE_IRREPS, EDGE_IRREPS, OUTPUT_FILTER
)
POLYNOMIAL = DESCRIPTOR.polynomial.squeeze_modes().flatten_coefficient_modes()
OUTPUT_IRREPS = DESCRIPTOR.outputs[0].irreps
SCALAR_OUTPUT_DIM = 64


def make_params(path: Path) -> None:
    key = jax.random.key(0)
    keys = jax.random.split(key, 7)
    params = {
        "embedding": jax.random.normal(keys[0], (2, NODE_IRREPS.dim), dtype=jnp.float64) * 0.1,
        "W1": jax.random.normal(keys[1], (NB, HIDDEN), dtype=jnp.float64) * 0.05,
        "b1": jax.random.normal(keys[2], (HIDDEN,), dtype=jnp.float64) * 0.01,
        "W2": jax.random.normal(keys[3], (HIDDEN, POLYNOMIAL.inputs[0].size), dtype=jnp.float64) * 0.05,
        "b2": jax.random.normal(keys[4], (POLYNOMIAL.inputs[0].size,), dtype=jnp.float64) * 0.01,
        "readout": jax.random.normal(keys[5], (SCALAR_OUTPUT_DIM,), dtype=jnp.float64) * 0.05,
        "rotation": jnp.array([0.31, -0.27, 0.19], dtype=jnp.float64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})


def load_params(path: Path) -> dict[str, jax.Array]:
    with np.load(path) as data:
        return {k: jnp.asarray(data[k]) for k in data.files}


def load_water306() -> tuple[np.ndarray, np.ndarray, list[str]]:
    base = Path("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks")
    cfg = np.load(base / "cfg.npz")
    omm = np.load(base / "omm.npz")
    pos = np.asarray(omm["md/pos"], dtype=np.float64)
    box = np.asarray(cfg["cubic/box"], dtype=np.float64)
    symbols = [str(s) for s in cfg["cubic/sym"]]
    return pos, box, symbols


def make_edges(pos: np.ndarray, box: np.ndarray, capacity: int):
    pairs = brute_pairs(pos, box, RCUT_NM)
    if len(pairs) == 0:
        raise RuntimeError("no pairs within cutoff")
    pairs = np.asarray(pairs, dtype=np.int64)
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    count = len(src)
    if count > capacity:
        raise RuntimeError(f"directed edges {count} exceed capacity {capacity}")
    src_pad = np.zeros(capacity, dtype=np.int64)
    dst_pad = np.zeros(capacity, dtype=np.int64)
    mask = np.zeros(capacity, dtype=bool)
    src_pad[:count], dst_pad[:count], mask[:count] = src, dst, True
    return src_pad, dst_pad, mask, count, len(pairs)


def cast_params(params: dict[str, jax.Array], dtype):
    return {k: jnp.asarray(v, dtype=dtype) for k, v in params.items()}


def radial_weights(r, mask, params, dtype):
    mu = jnp.linspace(0.05, RCUT_NM, NB, dtype=dtype)
    rb = jnp.exp(-((r[:, None] - mu[None, :]) / 0.05) ** 2)
    hidden = jnp.tanh(rb @ params["W1"] + params["b1"])
    weights = hidden @ params["W2"] + params["b2"]
    return weights * mask[:, None]


def edge_spherical_harmonics(vec, mask, dtype):
    safe_vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * RCUT_NM, 0.0, 0.0], dtype=dtype))
    norm = jnp.sqrt(jnp.sum(safe_vec * safe_vec, axis=-1, keepdims=True))
    unit = safe_vec / jnp.maximum(norm, jnp.array(1e-12, dtype=dtype))
    vector = cuex.RepArray(cue.Irreps(cue.O3, "1o"), unit, cue.ir_mul)
    harmonics = cuex.spherical_harmonics([0, 1, 2], vector, normalize=False)
    return harmonics.array


def make_operator(method: str, dtype):
    def operator(weights, nodes, harmonics, sender, receiver):
        [output] = cuex.segmented_polynomial(
            POLYNOMIAL,
            [weights, nodes, harmonics],
            [jax.ShapeDtypeStruct((nodes.shape[0], OUTPUT_IRREPS.dim), dtype)],
            [None, sender, None, receiver],
            method=method,
            options={"math_dtype": jnp.dtype(dtype).name},
            name=f"b1_{method}",
        )
        return output

    return operator


def model_inputs(pos, box, params, sender, receiver, mask, type_index, dtype):
    sender = jnp.asarray(sender)
    receiver = jnp.asarray(receiver)
    mask = jnp.asarray(mask)
    type_index = jnp.asarray(type_index)
    box = jnp.asarray(box, dtype=dtype)
    diagonal = jnp.diag(box)
    vec = pos[receiver] - pos[sender]
    frac = vec / diagonal
    vec = (frac - jnp.round(frac)) * diagonal
    safe_vec = jnp.where(
        mask[:, None], vec, jnp.array([2.0 * RCUT_NM, 0.0, 0.0], dtype=dtype)
    )
    r = jnp.sqrt(jnp.sum(safe_vec * safe_vec, axis=-1))
    weights = radial_weights(r, mask, params, dtype)
    harmonics = edge_spherical_harmonics(safe_vec, mask, dtype)
    nodes = params["embedding"][type_index]
    return weights, nodes, harmonics


def make_energy(method: str, dtype, params, sender, receiver, mask, type_index, box):
    operator = make_operator(method, dtype)

    def energy(pos):
        weights, nodes, harmonics = model_inputs(
            pos, box, params, sender, receiver, mask, type_index, dtype
        )
        output = operator(weights, nodes, harmonics, sender, receiver)
        node_energy = output[..., :SCALAR_OUTPUT_DIM] @ params["readout"]
        return jnp.sum(node_energy)

    return energy


def max_abs_tree(tree) -> float:
    leaves = jax.tree_util.tree_leaves(tree)
    return max(float(np.max(np.abs(np.asarray(x)))) for x in leaves)


def spread_tree(values) -> float:
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *values)
    return max_abs_tree(jax.tree_util.tree_map(lambda x: jnp.max(x, axis=0) - jnp.min(x, axis=0), stacked))


def max_tree_diff(a, b) -> float:
    return max_abs_tree(jax.tree_util.tree_map(lambda x, y: x - y, a, b))


def run_energy_arm(method, dtype, params, pos, box, sender, receiver, mask, type_index, repeats):
    energy = make_energy(method, dtype, params, sender, receiver, mask, type_index, box)
    evaluate = jax.jit(jax.value_and_grad(energy))
    started = time.perf_counter()
    first = evaluate(pos)
    jax.block_until_ready(first)
    compile_seconds = time.perf_counter() - started
    noise_e = 0.0
    noise_f = 0.0
    for _ in range(repeats - 1):
        current = evaluate(pos)
        jax.block_until_ready(current)
        noise_e = max(noise_e, abs(float(current[0]) - float(first[0])))
        noise_f = max(noise_f, float(jnp.max(jnp.abs(current[1] - first[1]))))
    return {
        "energy": float(first[0]),
        "force": -np.asarray(first[1]),
        "noise_energy": noise_e,
        "noise_force": noise_f,
        "compile_seconds": compile_seconds,
        "energy_fn": energy,
    }


def run_output_arm(method, dtype, inputs, sender, receiver, repeats):
    operator = jax.jit(make_operator(method, dtype))
    weights, nodes, harmonics = inputs
    first = operator(weights, nodes, harmonics, sender, receiver)
    jax.block_until_ready(first)
    noise = 0.0
    for _ in range(repeats - 1):
        current = operator(weights, nodes, harmonics, sender, receiver)
        jax.block_until_ready(current)
        noise = max(noise, float(jnp.max(jnp.abs(current - first))))
    return first, noise


def run_vjp_arm(method, dtype, params, inputs, sender, receiver, repeats):
    operator = make_operator(method, dtype)
    weights, nodes, harmonics = inputs

    def scalar(w, n, h):
        output = operator(w, n, h, sender, receiver)
        return jnp.sum(output[..., :SCALAR_OUTPUT_DIM] @ params["readout"])

    evaluate = jax.jit(jax.grad(scalar, argnums=(0, 1, 2)))
    started = time.perf_counter()
    first = evaluate(weights, nodes, harmonics)
    jax.block_until_ready(first)
    compile_seconds = time.perf_counter() - started
    noise = 0.0
    for _ in range(repeats - 1):
        current = evaluate(weights, nodes, harmonics)
        jax.block_until_ready(current)
        noise = max(noise, max_tree_diff(current, first))
    return {
        "grads": tuple(np.asarray(x) for x in first),
        "noise": noise,
        "compile_seconds": compile_seconds,
    }


def run_equivariance(method, dtype, capacity, n_atoms, sender, receiver, seed=123):
    rng = np.random.default_rng(seed)
    weights = jnp.asarray(rng.standard_normal((capacity, POLYNOMIAL.inputs[0].size)), dtype=dtype)
    nodes = cuex.RepArray(
        cue.IrrepsAndLayout(NODE_IRREPS, cue.ir_mul),
        jnp.asarray(rng.standard_normal((n_atoms, NODE_IRREPS.dim)), dtype=dtype),
    )
    harmonics = cuex.RepArray(
        cue.IrrepsAndLayout(EDGE_IRREPS, cue.ir_mul),
        jnp.asarray(rng.standard_normal((capacity, EDGE_IRREPS.dim)), dtype=dtype),
    )
    rotation = jnp.array([0.31, -0.27, 0.19], dtype=dtype)
    operator = jax.jit(make_operator(method, dtype))
    output = operator(weights, nodes.array, harmonics.array, sender, receiver)
    rotated_output = operator(
        weights,
        nodes.transform(rotation).array,
        harmonics.transform(rotation).array,
        sender,
        receiver,
    )
    expected = cuex.RepArray(
        cue.IrrepsAndLayout(OUTPUT_IRREPS, cue.ir_mul), output
    ).transform(rotation).array
    return float(jnp.max(jnp.abs(rotated_output - expected)))


def finite_difference_check(energy_fn, pos, force, h=1e-5, coordinates=18):
    evaluate = jax.jit(energy_fn)
    flat_pos = pos.reshape(-1)
    flat_force = force.reshape(-1)
    indices = np.arange(min(coordinates, len(flat_pos)), dtype=int)
    errors = []
    for index in indices:
        plus = flat_pos.copy()
        minus = flat_pos.copy()
        plus[index] += h
        minus[index] -= h
        e_plus = float(evaluate(plus.reshape(pos.shape)))
        e_minus = float(evaluate(minus.reshape(pos.shape)))
        fd = -(e_plus - e_minus) / (2.0 * h)
        errors.append(abs(fd - float(flat_force[index])))
    return max(errors), indices.tolist()


def lowering_evidence(method, dtype, params, pos, box, sender, receiver, mask, type_index, out_path):
    energy = make_energy(method, dtype, params, sender, receiver, mask, type_index, box)
    lowered = jax.jit(energy).lower(pos)
    text = lowered.as_text()
    out_path.write_text(text)
    custom_lines = [line.strip() for line in text.splitlines() if "stablehlo.custom_call" in line]
    return {
        "custom_call_count": len(custom_lines),
        "custom_call_lines": custom_lines,
        "api_version": 1 if any("@uniform_1d_cuda" in line for line in custom_lines) else None,
    }


def max_abs_array(value):
    return float(np.max(np.abs(np.asarray(value))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--params", default="experiments/2026-12-03_cueq_probe/params.npz")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 5:
        raise SystemExit("B1 requires at least 5 repeats for noise estimation")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params_path = Path(args.params)
    if not params_path.exists():
        make_params(params_path)
    params64 = load_params(params_path)
    params32 = cast_params(params64, jnp.float32)
    pos64, box64, symbols = load_water306()
    if len(symbols) != 306:
        raise RuntimeError(f"expected water306, got {len(symbols)} atoms")
    type_index = np.array([{"O": 0, "H": 1}[s] for s in symbols], dtype=np.int64)
    sender, receiver, mask, directed_count, unordered_count = make_edges(
        pos64, box64, args.capacity
    )
    pos32 = pos64.astype(np.float32)
    box32 = box64.astype(np.float32)

    arms = {}
    arms["ref64"] = run_energy_arm(
        "naive", jnp.float64, params64, jnp.asarray(pos64), jnp.asarray(box64),
        sender, receiver, mask, type_index, args.repeats,
    )
    arms["naive32"] = run_energy_arm(
        "naive", jnp.float32, params32, jnp.asarray(pos32), jnp.asarray(box32),
        sender, receiver, mask, type_index, args.repeats,
    )
    arms["cueq32"] = run_energy_arm(
        "uniform_1d", jnp.float32, params32, jnp.asarray(pos32), jnp.asarray(box32),
        sender, receiver, mask, type_index, args.repeats,
    )

    input_sets = {}
    output_sets = {}
    output_noise = {}
    for name, method, dtype, params, pos, box in (
        ("ref64", "naive", jnp.float64, params64, pos64, box64),
        ("naive32", "naive", jnp.float32, params32, pos32, box32),
        ("cueq32", "uniform_1d", jnp.float32, params32, pos32, box32),
    ):
        inputs = model_inputs(
            jnp.asarray(pos, dtype=dtype), jnp.asarray(box, dtype=dtype), params,
            sender, receiver, mask, type_index, dtype,
        )
        input_sets[name] = inputs
        output_sets[name], output_noise[name] = run_output_arm(
            method, dtype, inputs, sender, receiver, args.repeats
        )

    vjp = {
        "ref64": run_vjp_arm(
            "naive", jnp.float64, params64, input_sets["ref64"], sender, receiver, args.repeats
        ),
        "naive32": run_vjp_arm(
            "naive", jnp.float32, params32, input_sets["naive32"], sender, receiver, args.repeats
        ),
        "cueq32": run_vjp_arm(
            "uniform_1d", jnp.float32, params32, input_sets["cueq32"], sender, receiver, args.repeats
        ),
    }

    equivariance = {
        "ref64": run_equivariance("naive", jnp.float64, args.capacity, len(symbols), sender, receiver),
        "naive32": run_equivariance("naive", jnp.float32, args.capacity, len(symbols), sender, receiver),
        "cueq32": run_equivariance("uniform_1d", jnp.float32, args.capacity, len(symbols), sender, receiver),
    }

    fd_error, fd_indices = finite_difference_check(
        arms["ref64"]["energy_fn"], pos64, arms["ref64"]["force"], h=1e-5, coordinates=18
    )
    fd_limit = 1e-5 * max(1.0, max_abs_array(arms["ref64"]["force"]))

    lowering = {
        "naive32": lowering_evidence(
            "naive", jnp.float32, params32, jnp.asarray(pos32), jnp.asarray(box32),
            sender, receiver, mask, type_index, out / "model_naive32.mlir",
        ),
        "cueq32": lowering_evidence(
            "uniform_1d", jnp.float32, params32, jnp.asarray(pos32), jnp.asarray(box32),
            sender, receiver, mask, type_index, out / "model_cueq32.mlir",
        ),
    }

    energy_noise = max(arms["naive32"]["noise_energy"], arms["cueq32"]["noise_energy"])
    force_noise = max(arms["naive32"]["noise_force"], arms["cueq32"]["noise_force"])
    vjp_noise = max(vjp["naive32"]["noise"], vjp["cueq32"]["noise"])
    energy_error = abs(arms["cueq32"]["energy"] - arms["ref64"]["energy"])
    energy_baseline = abs(arms["naive32"]["energy"] - arms["ref64"]["energy"])
    force_error = max_abs_array(arms["cueq32"]["force"] - arms["ref64"]["force"])
    force_baseline = max_abs_array(arms["naive32"]["force"] - arms["ref64"]["force"])
    output_noise_value = max(output_noise["naive32"], output_noise["cueq32"])
    output_error = max_abs_array(output_sets["cueq32"] - output_sets["ref64"])
    output_baseline = max_abs_array(output_sets["naive32"] - output_sets["ref64"])
    vjp_errors = [
        max_abs_array(cueq - ref)
        for cueq, ref in zip(vjp["cueq32"]["grads"], vjp["ref64"]["grads"])
    ]
    vjp_baselines = [
        max_abs_array(naive - ref)
        for naive, ref in zip(vjp["naive32"]["grads"], vjp["ref64"]["grads"])
    ]

    checks = {
        "forward_energy": energy_error <= 2.0 * max(energy_baseline, energy_noise),
        "forward_output": output_error <= 2.0 * max(output_baseline, output_noise_value),
        "force": force_error <= 2.0 * max(force_baseline, force_noise),
        "vjp": all(
            error <= 2.0 * max(baseline, vjp_noise)
            for error, baseline in zip(vjp_errors, vjp_baselines)
        ),
        "equivariance": equivariance["cueq32"] <= 2.0 * max(equivariance["naive32"], 1e-6),
        "finite_difference": fd_error <= fd_limit,
        "lowering_target": (
            lowering["cueq32"]["custom_call_count"] == 1
            and "@uniform_1d_cuda" in lowering["cueq32"]["custom_call_lines"][0]
            and lowering["naive32"]["custom_call_count"] == 0
        ),
    }

    result = {
        "capacity": args.capacity,
        "n_atoms": len(symbols),
        "unordered_pairs": unordered_count,
        "directed_edges": directed_count,
        "repeats": args.repeats,
        "energy": {name: arms[name]["energy"] for name in arms},
        "force_max_abs": {name: max_abs_array(arms[name]["force"]) for name in arms},
        "noise": {
            "energy": {name: arms[name]["noise_energy"] for name in arms},
            "force": {name: arms[name]["noise_force"] for name in arms},
            "output": output_noise,
            "vjp": {name: vjp[name]["noise"] for name in vjp},
        },
        "errors": {
            "energy_cueq_minus_ref": energy_error,
            "energy_naive32_minus_ref": energy_baseline,
            "output_cueq_minus_ref": output_error,
            "output_naive32_minus_ref": output_baseline,
            "force_cueq_minus_ref": force_error,
            "force_naive32_minus_ref": force_baseline,
            "vjp_cueq_minus_ref": vjp_errors,
            "vjp_naive32_minus_ref": vjp_baselines,
        },
        "equivariance_max_abs": equivariance,
        "finite_difference": {
            "h_nm": 1e-5,
            "coordinates": fd_indices,
            "max_abs_error": fd_error,
            "limit": fd_limit,
        },
        "lowering": lowering,
        "compile_seconds": {
            "energy": {name: arms[name]["compile_seconds"] for name in arms},
            "vjp": {name: vjp[name]["compile_seconds"] for name in vjp},
        },
        "checks": checks,
        "pass": all(checks.values()),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
