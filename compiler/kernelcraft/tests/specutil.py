"""测试夹具(批次 0/1 共用):构造合法 spec、写二进制状态文件(零依赖)。"""
from __future__ import annotations

import json
from pathlib import Path

from kernelcraft.api import npylite

N = 1024


def base_spec():
    """C0 形态的合法 spec(bond + lj,与 examples/step_specs/c0.json 同构)。"""
    return {
        "schema_version": "0",
        "run_identity": {"run_id": "kc-v0-test-base"},
        "system": {
            "n_particles": N,
            "pbc": True,
            "box": [3.912, 3.912, 3.912],
            "topology": {
                "bonds": [[0, 1], [2, 3], [4, 5], [6, 7]],
                "exclusions": "1-2",
            },
            "masses": {"file": "masses.npy"},
            "initial_state": {"file": "state_step0.npz"},
        },
        "contract": {
            "units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
            "precision": {"policy": "float64"},
            "operators_declared": ["bond", "lj"],
        },
        "operators": [
            {
                "name": "bond",
                "type": "harmonic_bond",
                "kind": "force_provider",
                "params": {"k": 2500.0, "r0": 0.152},
                "inputs": [{"buffer": "positions", "epoch": "t"}],
                "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
            },
            {
                "name": "lj",
                "type": "lj_cutoff",
                "kind": "force_provider",
                "params": {"epsilon": 0.35, "sigma": 0.32, "cutoff": 0.9},
                "inputs": [{"buffer": "positions", "epoch": "t"}],
                "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
            },
        ],
        "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
        "execution": {
            "trace": {
                "dot": True,
                "json_ir": True,
                "timeline": True,
                "buffer_lifetimes": True,
                "write_counts": True,
            },
            "determinism_level": "run_to_run",
        },
        "validation": {
            "oracle": ["cpu_fp64"],
            "nve_steps": 1000,
            "tolerance_policy": {
                "path": "tolerance/kernelcraft-v0/base.json",
                "version": "0.1.0",
            },
            "compare_intermediates": True,
        },
    }


def add_op(spec, op):
    """加算子并同步 operators_declared(避免 P109 噪声)。"""
    spec["operators"].append(op)
    spec["contract"]["operators_declared"].append(op["name"])


def write_state_files(dirpath, n=N):
    """写 masses.npy + state_step0.npz(确定性内容,仅头/形状被校验)。"""
    d = Path(dirpath)
    masses = [1.0 + 0.001 * (i % 7) for i in range(n)]
    (d / "masses.npy").write_bytes(npylite.npy_bytes(masses, (n,)))
    pos = [0.001 * (i % 3900) for i in range(3 * n)]
    vel = [0.0] * (3 * n)
    (d / "state_step0.npz").write_bytes(npylite.npz_bytes({
        "positions": npylite.npy_bytes(pos, (n, 3)),
        "velocities": npylite.npy_bytes(vel, (n, 3)),
    }))
    return d
