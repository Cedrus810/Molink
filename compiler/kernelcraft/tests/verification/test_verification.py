"""批次 5 验收(03 批次 5;04 §1–§3;D-6)。

- 容差策略文件:每项单一模式(relative)、有标定历史;未标定项 tau 为 null。
- 漂移估计器:合成序列上能找回已知斜率,且 CI 覆盖真值。
- 计划层报告字节级可复现(D-6):同环境两次 build 的 report.json 逐字节相等,
  且所有判定项通过(OpenMM CUDA 栏按策略为 null,不作判定)。需要 GPU。
- OpenMM 8.6.1 Reference 对齐子集:需 openmm_8.6_dev,否则 skip(D-2)。
"""
import json
from pathlib import Path

import numpy as np
import pytest

from kernelcraft.verification import nve_drift
from kernelcraft.verification.tolerance import DEFAULT, Policy

EXAMPLE_C1 = Path(__file__).resolve().parents[2] / "examples" / "step_specs" / "c1.json"


def test_policy_file_well_formed():
    pol = Policy()
    assert pol.version == "0.1.0"
    spec = json.loads(EXAMPLE_C1.read_text(encoding="utf-8"))
    tp = spec["validation"]["tolerance_policy"]
    assert DEFAULT.as_posix().endswith(tp["path"]) and tp["version"] == pol.version
    for name, it in pol.items.items():
        assert it["mode"] == "relative", name           # 不混用 abs/rel(02 §5.2)
        assert it["calibration_history"], name
        assert (it["tau"] is None) == (it["status"] != "calibrated"), name
        if it["tau"] is not None:                         # tau 不比实测更紧(§8.2)
            worst = max(h["worst"] for h in it["calibration_history"])
            assert it["tau"] >= 1e3 * worst, name


def test_drift_estimator_exact_on_linear():
    t = np.linspace(0.02, 40.0, 2000)
    s = nve_drift.drift_stats(t, 360.0 + 0.01 * t)
    assert abs(s["slope_kJ_per_mol_per_ps"] - 0.01) <= 1e-12   # 只剩舍入
    assert s["slope_ci95_halfwidth"] <= 1e-10
    assert nve_drift.drift_stats(t, 360.0 + 0.01 * t) == s      # 确定性


def test_drift_ci_coverage_white_noise():
    """白噪声下 95% CI 的覆盖率:400 个固定种子,二项 3σ = ±3.3% → 判 0.90–0.99。"""
    t = np.linspace(0.02, 40.0, 2000)
    hit = 0
    for seed in range(400):
        h = 360.0 + 0.01 * t + np.random.default_rng(seed).normal(0, 0.02, t.size)
        s = nve_drift.drift_stats(t, h)
        hit += abs(s["slope_kJ_per_mol_per_ps"] - 0.01) <= s["slope_ci95_halfwidth"]
    assert 0.90 <= hit / 400 <= 0.99, hit / 400


def _lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def test_report_byte_identical_and_passing():
    from kernelcraft.verification import oracle_harness as oh
    lib = _lib()
    r1, _m1 = oh.build(lib, with_drift=False)
    r2, _m2 = oh.build(lib, with_drift=False)
    assert oh._dump(r1) == oh._dump(r2)                 # D-6
    dumped = oh._dump(r1)
    for bad in ("/home", "/tmp", "timestamp", "hostname"):
        assert bad not in dumped                          # I8
    judged = (r1["gpu_vs_oracle"] + r1["executor_vs_reference_md"]["items"]
              + r1["openmm_aligned"]["items"] + r1["defect_injection"])
    fails = [x["id"] for x in judged if x.get("pass") is False]
    assert fails == [], fails
    assert all(x["pass"] for x in r1["defect_injection"])


def test_openmm_reference_aligned():
    openmm = pytest.importorskip("openmm")
    if openmm.__version__ != "8.6.1":
        pytest.skip(f"openmm {openmm.__version__} ≠ 8.6.1(D-2;用 openmm_8.6_dev 跑)")
    from kernelcraft.verification import oracle_harness as oh
    meas = {}
    tr = oh.openmm_track(Policy(), meas)
    judged = [x for x in tr["items"] if "pass" in x]
    assert judged and all(x["pass"] for x in judged)
    assert any(x.get("aligned") is False for x in tr["items"])  # 不对齐项分栏列出
