"""批次 4 验收:连续 NVE(无 fusion)+ 能量记录 + trace 与实际执行核对
(03 批次 4;06 §2.7)。需要 GPU,否则整模块 skip。

对照物:verification/reference_md.py(CPU float64 oracle 的整步 VV,同一计划
语义、不共享代码)。比较的量:record(energy_total kJ/mol、cv_value、rmsd nm)
与末态坐标/速度(nm、nm/ps)。容差依据见各断言注释与 RESULTS。
"""
import numpy as np
import pytest

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import executor, trace
from kernelcraft.tools import trace_print
from kernelcraft.verification.reference_md import run_reference

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

N = 64
NSTEPS = 200
EVERY = 10


def _system():
    rng = np.random.default_rng(64)
    g = np.arange(4) * 0.5
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    x += rng.uniform(-0.03, 0.03, size=x.shape)
    v = rng.normal(0.0, 0.3, size=x.shape)
    m = rng.uniform(12.0, 16.0, size=N)
    return x, v, m


X0, V0, M = _system()
REF = {"rmsd": X0[:16] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T + 0.1}


def _spec():
    def op(name, type_, kind, params, force=True):
        o = {"name": name, "type": type_, "kind": kind, "params": params,
             "inputs": [{"buffer": "positions", "epoch": "t"}], "outputs": []}
        if force:
            o["outputs"] = [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]
        return o

    ops = [
        op("bond", "harmonic_bond", "force_provider", {"k": 1000.0, "r0": 0.5}),
        op("lj", "lj_cutoff", "force_provider",
           {"epsilon": 0.5, "sigma": 0.3, "cutoff": 0.95}),
        op("cv_d", "cv_distance_bias", "force_provider",
           {"i": 0, "j": 21, "k": 50.0, "d0": 0.6}),
        op("cv_c", "cv_contact_bias", "force_provider",
           {"group_a": {"indices": list(range(8))},
            "group_b": {"indices": list(range(8, 24))},
            "r0": 0.55, "p": 6, "k": 2.0, "c0": 3.0}),
        op("rmsd", "rmsd_observer", "observer",
           {"group": {"indices": list(range(16))}, "ref_file": "ref.npy"}, force=False),
    ]
    return {
        "schema_version": "0",
        "run_identity": {"run_id": "kc-v0-nve-short"},
        "system": {"n_particles": N, "pbc": True, "box": [2.0, 2.0, 2.0],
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
        "validation": {"oracle": ["cpu_fp64"], "nve_steps": NSTEPS,
                       "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json",
                                            "version": "0.1.0"},
                       "compare_intermediates": True},
    }


SPEC = _spec()
IR = build_step_ir(SPEC)


@pytest.fixture(scope="module")
def runs():
    plan = executor.lower(IR, SPEC, M, X0, V0, refs=REF)
    gpu = executor.run(LIB, plan, NSTEPS, record_every=EVERY, trace_steps=2)
    cpu = run_reference(SPEC, M, X0, V0, NSTEPS, record_every=EVERY, refs=REF)
    return plan, gpu, cpu


def test_records_match_reference(runs):
    _plan, gpu, cpu = runs
    assert set(gpu["records"]) == set(cpu["records"]) == {
        "energy_total@t+1", "kinetic_energy@t+1", "cv_value.cv_d@t+1",
        "cv_value.cv_c@t+1", "rmsd.rmsd@t"}
    for k, g in gpu["records"].items():
        c = cpu["records"][k]
        assert g.shape == (NSTEPS // EVERY,)
        # 相对整条序列量级(能量会过零,不能逐点除)。2080 Ti 实测 ≤ 1e-13;
        # 差别只来自求和顺序/FMA,200 步(0.4 ps)内未见轨迹放大(Δx 1 步 1.7e-18 →
        # 200 步 4.4e-16 nm)。容差 1e-9 ≈ 实测 1e4 倍;适用本 64 粒子、200 步体系。
        assert np.max(np.abs(g - c)) <= 1e-9 * np.max(np.abs(c)), k


def test_final_state_matches_reference(runs):
    _plan, gpu, cpu = runs
    # 实测末态 |Δx| 4.4e-16 nm、|Δv| 3.7e-15 nm/ps(量级 ~1.5);容差同上 1e-9 相对
    for k in ("positions", "velocities"):
        g, c = gpu["final"][k], cpu["final"][k]
        assert np.max(np.abs(g - c)) <= 1e-9 * np.max(np.abs(c)), k


def test_trace_matches_execution(runs):
    plan, gpu, _cpu = runs
    t = gpu["trace"]
    assert t["step_ops"] == IR["topo_order"]            # 发射序 = 计划全序
    assert set(t["launch_counts"].values()) == {NSTEPS}  # 每条每 step 恰一次
    assert t["sync_count"] == NSTEPS + 1                 # boot 1 + 每 step 1
    assert trace.write_count_mismatches(IR, gpu, NSTEPS) == {}
    tl = t["timeline_ms"]                                 # 单 stream:顺序执行
    assert tl.shape == (2, len(plan.step), 2)
    assert np.all(tl[:, :, 1] >= tl[:, :, 0])
    assert np.all(np.diff(tl[:, :, 0], axis=1) >= 0)
    text = trace_print.format_report(trace.report(IR, gpu, NSTEPS))
    assert "不一致" not in text


def test_boot_is_force_block_only(runs):
    plan, _gpu, _cpu = runs
    types = [o["type"] for o in IR["operators"] if o["id"] in
             {oid for oid, _ in plan.boot}]
    assert set(types) == {"force_zero", "harmonic_bond", "lj_cutoff",
                          "cv_distance_bias", "cv_contact_bias"}


def test_energy_records_deterministic():
    plan = executor.lower(IR, SPEC, M, X0, V0, refs=REF)
    a = executor.run(LIB, plan, 50, record_every=5)["records"]["energy_total@t+1"]
    b = executor.run(LIB, plan, 50, record_every=5)["records"]["energy_total@t+1"]
    # 力用 atomic(不宣称逐位),轨迹会因此有末位差;能量记录只在同一轨迹下逐位确定,
    # 故这里只要求重复运行差在舍入量级(放大后),不要求逐位相等
    assert np.max(np.abs(a - b)) <= 1e-9 * np.max(np.abs(a))
