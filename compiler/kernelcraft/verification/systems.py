"""批次 5 验证用的固定体系(固定种子;与 tests/kernels、tests/md 同构)。"""
from __future__ import annotations

import copy

import numpy as np


def grid(m, spacing, jitter, seed):
    rng = np.random.default_rng(seed)
    g = np.arange(m) * spacing
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    return x + rng.uniform(-jitter, jitter, size=x.shape)


X27 = grid(3, 0.8, 0.1, 20261113)
X512 = grid(8, 0.45, 0.05, 512)
B27 = [[0, 9], [9, 18], [0, 18], [1, 2], [13, 14]]
B512 = [[i, i + 1] for i in range(0, 510, 2)]

# (名, type, params, 坐标, box, bonds)
SINGLE_OP_CASES = [
    ("bond-27", "harmonic_bond", {"k": 2500.0, "r0": 0.8}, X27, [2.4] * 3, B27),
    ("lj-27", "lj_cutoff", {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.1}, X27, [2.4] * 3, B27),
    ("cvd-27", "cv_distance_bias", {"i": 0, "j": 13, "k": 100.0, "d0": 0.4}, X27, [2.4] * 3, B27),
    ("cvc-27", "cv_contact_bias", {"group_a": {"indices": [0, 1, 2, 3]},
                                   "group_b": {"indices": [3, 4, 5, 13]},
                                   "r0": 0.9, "p": 6, "k": 10.0, "c0": 1.0},
     X27, [2.4] * 3, B27),
    ("bond-512", "harmonic_bond", {"k": 2500.0, "r0": 0.45}, X512, [3.6] * 3, B512),
    ("lj-512", "lj_cutoff", {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.2}, X512, [3.6] * 3, B512),
]


def md_system():
    """64 粒子 MD 体系(= tests/md/test_nve_short.py):返回 spec, masses, x0, v0, refs。"""
    rng = np.random.default_rng(64)
    g = np.arange(4) * 0.5
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    x += rng.uniform(-0.03, 0.03, size=x.shape)
    v = rng.normal(0.0, 0.3, size=x.shape)
    m = rng.uniform(12.0, 16.0, size=64)
    refs = {"rmsd": x[:16] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T + 0.1}

    def op(name, type_, kind, params, force=True):
        o = {"name": name, "type": type_, "kind": kind, "params": params,
             "inputs": [{"buffer": "positions", "epoch": "t"}], "outputs": []}
        if force:
            o["outputs"] = [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]
        return o

    ops = [
        op("bond", "harmonic_bond", "force_provider", {"k": 1000.0, "r0": 0.5}),
        op("lj", "lj_cutoff", "force_provider", {"epsilon": 0.5, "sigma": 0.3, "cutoff": 0.95}),
        op("cv_d", "cv_distance_bias", "force_provider", {"i": 0, "j": 21, "k": 50.0, "d0": 0.6}),
        op("cv_c", "cv_contact_bias", "force_provider",
           {"group_a": {"indices": list(range(8))}, "group_b": {"indices": list(range(8, 24))},
            "r0": 0.55, "p": 6, "k": 2.0, "c0": 3.0}),
        op("rmsd", "rmsd_observer", "observer",
           {"group": {"indices": list(range(16))}, "ref_file": "ref.npy"}, force=False),
    ]
    spec = {
        "schema_version": "0",
        "run_identity": {"run_id": "kc-v0-md64"},
        "system": {"n_particles": 64, "pbc": True, "box": [2.0, 2.0, 2.0],
                   "topology": {"bonds": [[2 * i, 2 * i + 1] for i in range(8)],
                                "exclusions": "1-2"},
                   "masses": {"file": "masses.npy"},
                   "initial_state": {"file": "state_step0.npz"}},
        "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                     "precision": {"policy": "float64"},
                     "operators_declared": [o["name"] for o in ops]},
        "operators": ops,
        "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
        "execution": {"trace": {k: True for k in ("dot", "json_ir", "timeline",
                                                  "buffer_lifetimes", "write_counts")},
                      "determinism_level": "run_to_run"},
        "validation": {"oracle": ["cpu_fp64", "openmm_aligned"], "nve_steps": 20000,
                       "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json",
                                            "version": "0.1.0"},
                       "compare_intermediates": True},
    }
    return spec, m, x, v, refs


def smooth_vacuum(spec):
    """去 LJ、去 PBC 的变体:只剩光滑势,用于验证 VV 二阶(涨落比应 ≈ 4)。"""
    sp = copy.deepcopy(spec)
    sp["operators"] = [o for o in sp["operators"] if o["type"] != "lj_cutoff"]
    sp["contract"]["operators_declared"] = [o["name"] for o in sp["operators"]]
    sp["system"]["pbc"] = False
    sp["system"].pop("box", None)
    sp["run_identity"]["run_id"] = "kc-v0-md64-smooth-vacuum"
    return sp


def cv_md_system(nd, nc):
    """md64 + nd 个 distance bias + nc 个 contact bias(V1-3/V1-4/V1-5 身份变换测试共用;rmsd 观测保留在末尾)。"""
    spec, m, x, v, refs = md_system()
    base = [o for o in spec["operators"] if o["type"] in ("harmonic_bond", "lj_cutoff")]
    extra = []
    for c in range(max(nd, nc)):
        if c < nd:
            extra.append({"name": f"cvd{c}", "type": "cv_distance_bias", "kind": "force_provider",
                          "params": {"i": c, "j": 32 + c, "k": 5.0 + c, "d0": 0.8},
                          "inputs": [{"buffer": "positions", "epoch": "t"}],
                          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        if c < nc:
            extra.append({"name": f"cvc{c}", "type": "cv_contact_bias", "kind": "force_provider",
                          "params": {"group_a": {"indices": [2 * c, 2 * c + 1, 2 * c + 2]},
                                     "group_b": {"indices": [40 + c, 41 + c, 2 * c + 1]},
                                     "r0": 0.5, "p": 6, "k": 1.0 + c, "c0": 1.0},
                          "inputs": [{"buffer": "positions", "epoch": "t"}],
                          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
    rmsd = [o for o in spec["operators"] if o["type"] == "rmsd_observer"]
    spec["operators"] = base + extra + rmsd
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    return spec, m, x, v, refs
