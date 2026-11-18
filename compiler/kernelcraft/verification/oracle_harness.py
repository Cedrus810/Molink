"""批次 5 验证套件(03 批次 5;04 §1–§3)。一次运行产出三份文件:

- report.json      计划层:每项 = 判定(true/false/null)+ 容差引用 policy@version#item;
                   漂移段只写方法与配置。**同环境同输入字节级一致**(D-6;无时戳/路径/
                   主机名,I8)。
- measurements.json 执行层:各项实测残差、漂移统计数字(atomic 累加次序会让末位变动,
                   只要求统计可复现,06 §0)。
- env_manifest.json 环境指纹(env_fingerprint.py)。

用法(仓库根目录;OpenMM 轨道需 openmm_8.6_dev,D-2):
  PYTHONPATH=compiler /home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python \
      -m kernelcraft.verification.oracle_harness <输出目录> [--drift-ps 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..analysis.build import build_step_ir
from ..backends.cuda import binding_table as bt
from ..operators import oracle
from ..runtime import executor
from . import cross_check, env_fingerprint, nve_drift, systems
from .reference_md import run_reference
from .tolerance import Policy

_TESTS_VERIFIER = Path(__file__).resolve().parents[1] / "tests" / "verifier"


def _dump(obj):
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _rel_force(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _item(pol, iid, item, value, meas):
    meas[iid] = value
    return {"id": iid, "tolerance": pol.ref(item), "pass": pol.judge(item, value)}


def gpu_vs_oracle(lib, pol, meas):
    out = []
    for name, t, p, x, box, bonds in systems.SINGLE_OP_CASES:
        for tag, bx in (("pbc", box), ("vac", None)):
            rel = cross_check.compare(lib, t, p, x, box=bx, bonds=bonds)
            out.append(_item(pol, f"gpu/{name}/{tag}/energy", "gpu_vs_oracle_energy",
                             rel["energy"], meas))
            out.append(_item(pol, f"gpu/{name}/{tag}/force", "gpu_vs_oracle_force",
                             rel["forces"], meas))
            if "cv_value" in rel:
                out.append(_item(pol, f"gpu/{name}/{tag}/cv_value", "gpu_vs_oracle_record",
                                 rel["cv_value"], meas))
    return out


def openmm_track(pol, meas):
    try:
        from . import openmm_oracle as om
        ver, git = om.openmm_version()
    except ImportError as e:
        return {"status": f"skipped: 无 openmm({e.__class__.__name__})", "items": []}
    if ver != "8.6.1":
        return {"status": f"skipped: openmm {ver} ≠ 钉定 8.6.1(D-2)", "items": []}
    items, cuda = [], []
    for name, t, p, x, box, bonds in systems.SINGLE_OP_CASES:
        if t not in om.ALIGNED:
            items.append({"id": f"openmm/{name}", "aligned": False,
                          "reason": "不在严格对齐子集(04 §2.2),分栏不比"})
            continue
        for tag, bx in (("pbc", box), ("vac", None)):
            o = oracle.evaluate(t, p, x, box=bx, bonds=bonds)
            r = om.evaluate(t, p, x, box=bx, bonds=bonds, platform="Reference")
            items.append(_item(pol, f"openmm/{name}/{tag}/energy",
                               "openmm_reference_vs_oracle_energy",
                               abs(r["energy"] - o["energy"]) / abs(o["energy"]), meas))
            items.append(_item(pol, f"openmm/{name}/{tag}/force",
                               "openmm_reference_vs_oracle_force",
                               _rel_force(r["forces"], o["forces"]), meas))
            iid = f"openmm_cuda/{name}/{tag}/force"
            try:
                c = om.evaluate(t, p, x, box=bx, bonds=bonds, platform="CUDA")
                cuda.append(_item(pol, iid, "openmm_cuda_vs_reference",
                                  _rel_force(c["forces"], r["forces"]), meas))
            except Exception as e:  # noqa: BLE001 — 平台不可用如实记录
                meas[iid] = f"不可用:{str(e)[:80]}"
                cuda.append({"id": iid, "tolerance": pol.ref("openmm_cuda_vs_reference"),
                             "pass": None, "available": False})
    return {"status": f"openmm {ver} ({git[:7]})", "items": items,
            "cuda_platform": {"status": pol.items["openmm_cuda_vs_reference"]["status"],
                              "items": cuda}}


def md_track(lib, pol, meas, nsteps=200, every=10):
    spec, m, x, v, refs = systems.md_system()
    ir = build_step_ir(spec)
    gpu = executor.run(lib, executor.lower(ir, spec, m, x, v, refs=refs), nsteps,
                       record_every=every)
    cpu = run_reference(spec, m, x, v, nsteps, record_every=every, refs=refs)
    out = []
    for k in sorted(cpu["records"]):
        g, c = gpu["records"][k], cpu["records"][k]
        out.append(_item(pol, f"md/record/{k}", "executor_vs_reference_md_record",
                         float(np.max(np.abs(g - c)) / np.max(np.abs(c))), meas))
    for k in ("positions", "velocities"):
        out.append(_item(pol, f"md/final/{k}", "executor_vs_reference_md_state",
                         _rel_force(gpu["final"][k], cpu["final"][k]), meas))
    return {"system": "verification/systems.md_system(64 粒子,PBC)", "nsteps": nsteps,
            "record_every": every, "items": out}


def drift_track(lib, meas, duration_ps):
    spec, m, x, v, refs = systems.md_system()
    out = {"systems": {}}
    out["method"] = ("H = kinetic_energy@t+1 + energy_total@t+1;块均值(10 块)最小二乘"
                     "斜率,95% CI = t(0.975, 8) × SE;同时长 dt 与 dt/2 两跑,涨落比"
                     " σ(dt)/σ(dt/2) 作诊断(光滑势 VV 应 ≈ 4),不设阈值")
    for tag, sp in (("md64_pbc_full", spec), ("md64_smooth_vacuum", systems.smooth_vacuum(spec))):
        ir = build_step_ir(sp)
        r = nve_drift.dt_halving(lib, ir, sp, m, x, v, duration_ps, 0.02, refs=refs)
        meas[f"drift/{tag}"] = r
        out["systems"][tag] = {"duration_ps": duration_ps, "dt_ps": sp["integrator"]["dt_ps"],
                               "record_interval_ps": 0.02,
                               "operators": [o["type"] for o in sp["operators"]],
                               "pbc": sp["system"]["pbc"]}
    return out


def injection_track():
    sys.path.insert(0, str(_TESTS_VERIFIER))
    sys.path.insert(0, str(_TESTS_VERIFIER.parent))
    from defect_injection import INJECTIONS  # noqa: E402
    from test_rules_positive import SPECS  # noqa: E402
    from ..analysis.verifier import rules
    out = []
    for iid, base, expected, fn in INJECTIONS:
        codes = sorted({x.code for x in rules.verify(fn(build_step_ir(SPECS[base])))})
        out.append({"id": iid, "expected": sorted(expected), "caught": codes,
                    "pass": set(expected) <= set(codes)})
    return out


def build(lib, drift_ps=40.0, with_drift=True):
    pol = Policy()
    meas = {}
    report = {
        "schema": "kernelcraft-v0-verification-report/1",
        "tolerance_policy": f"{pol.policy_id}@{pol.version}",
        "kernel_arch": f"sm_{lib.arch}",
        "gpu_vs_oracle": gpu_vs_oracle(lib, pol, meas),
        "openmm_aligned": openmm_track(pol, meas),
        "executor_vs_reference_md": md_track(lib, pol, meas),
        "defect_injection": injection_track(),
        "env_manifest": "env_manifest.json",
    }
    if with_drift:
        report["nve_drift"] = drift_track(lib, meas, drift_ps)
    return report, meas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--drift-ps", type=float, default=40.0)
    a = ap.parse_args(argv)
    lib = bt.load()
    report, meas = build(lib, a.drift_ps)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(_dump(report), encoding="utf-8")
    (out / "measurements.json").write_text(_dump(meas), encoding="utf-8")
    (out / "env_manifest.json").write_text(_dump(env_fingerprint.fingerprint(lib)),
                                           encoding="utf-8")
    print(f"wrote {out}/report.json, measurements.json, env_manifest.json")


if __name__ == "__main__":
    main()
