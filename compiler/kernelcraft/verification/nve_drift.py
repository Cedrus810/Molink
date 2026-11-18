"""NVE 能量漂移统计(04 §1 轨迹/统计证据链;RFC §15.3)。

量:总能量 H(t) = K(t) + U(t)(kJ/mol),取 record kinetic_energy@t+1 与
energy_total@t+1(同一时刻,05 §2)。只适用于保守力、无 thermostat 的体系
(02 §5.4)。

估计方法(报告必须写明):
- 漂移斜率:把记录序列等分为 B = 10 块,取块均值,对块中心时刻做最小二乘
  直线拟合;斜率标准误由块均值残差给出,95% 置信区间 = t(0.975, B−2 = 8)
  × SE,t = 2.306。取块均值是为了压掉块内的快速振荡与相关性;块数固定,
  不按结果调。
- 涨落:H 的标准差(kJ/mol)。
- 步长诊断(非判定):同样时长分别用 dt 与 dt/2 跑,涨落比 σ(dt)/σ(dt/2)。
  对光滑势的 VV,影子哈密顿量使 H 涨落 ∝ dt²,比值应接近 4;plain truncation
  (SS-6)在粒子对穿越 cutoff 时引入与 dt 无关的跳变,会把比值拉离 4。
  该比值只作诊断写进报告,不设阈值(全局规则 §8)。
"""
from __future__ import annotations

import copy

import numpy as np

from ..runtime import executor

T_975_DOF8 = 2.306  # Student t,双侧 95%,自由度 8
BLOCKS = 10


def drift_stats(times_ps, h):
    t = np.asarray(times_ps, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    nb = len(h) // BLOCKS
    if nb < 1:
        raise ValueError(f"记录点 {len(h)} 少于块数 {BLOCKS}")
    tb = t[:nb * BLOCKS].reshape(BLOCKS, nb).mean(axis=1)
    hb = h[:nb * BLOCKS].reshape(BLOCKS, nb).mean(axis=1)
    tc = tb - tb.mean()
    slope = float(np.sum(tc * (hb - hb.mean())) / np.sum(tc * tc))
    resid = hb - (hb.mean() + slope * tc)
    se = float(np.sqrt(np.sum(resid ** 2) / (BLOCKS - 2) / np.sum(tc * tc)))
    return {
        "slope_kJ_per_mol_per_ps": slope,
        "slope_ci95_halfwidth": T_975_DOF8 * se,
        "h_mean_kJ_per_mol": float(h.mean()),
        "h_std_kJ_per_mol": float(h.std()),
        "n_records": int(len(h)),
        "blocks": BLOCKS,
        "method": "块均值(10 块)最小二乘斜率,95% CI = t(0.975, 8) × SE",
    }


def run_drift(lib, ir, spec, masses, x0, v0, nsteps, record_every, refs=None, dt=None):
    sp = copy.deepcopy(spec)
    if dt is not None:
        sp["integrator"]["dt_ps"] = float(dt)
    dt_ps = float(sp["integrator"]["dt_ps"])
    plan = executor.lower(ir, sp, masses, x0, v0, refs=refs)
    rec = executor.run(lib, plan, nsteps, record_every=record_every)["records"]
    h = rec["kinetic_energy@t+1"] + rec["energy_total@t+1"]
    times = dt_ps * record_every * np.arange(1, len(h) + 1)
    out = drift_stats(times, h)
    out.update({"dt_ps": dt_ps, "nsteps": int(nsteps), "duration_ps": dt_ps * nsteps,
                "record_every": int(record_every), "n_particles": int(len(x0))})
    return out


def dt_halving(lib, ir, spec, masses, x0, v0, duration_ps, record_interval_ps, refs=None):
    """同一时长:dt 与 dt/2 两跑,返回两份统计与涨落比(诊断,不判定)。"""
    dt = float(spec["integrator"]["dt_ps"])
    runs = {}
    for name, d in (("dt", dt), ("dt_half", dt / 2)):
        ns = int(round(duration_ps / d))
        every = max(1, int(round(record_interval_ps / d)))
        runs[name] = run_drift(lib, ir, spec, masses, x0, v0, ns, every, refs=refs, dt=d)
    ratio = runs["dt"]["h_std_kJ_per_mol"] / runs["dt_half"]["h_std_kJ_per_mol"]
    return {"runs": runs, "fluctuation_ratio_dt_over_half": float(ratio),
            "expected_for_smooth_potential": 4.0}
