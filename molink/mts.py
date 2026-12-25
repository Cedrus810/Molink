"""多时间步(rRESPA):贵而慢的力组每 n 步算一次(2026-12-23;docs/DESIGN_2026-12-23_MTS.md)。

  integrator = molink.mts.integrator(system, slow=[5], every=2, step_ps=0.002, temperature=300, friction=1.0)
积分器是 OpenMM 自带的 MTSIntegrator / MTSLangevinIntegrator,这里只负责把力组分对:slow 里的力组每个外步算一次,其余全部力组算 every 次。
积分器的一步 = 一个外步 = every × step_ps:`molink run` 的步号、report / save 的间隔都按外步数。先把要加的力都加进 System 再调。
`molink run`:组合配置写 mts: {slow: [5], every: 2, step_ps: 0.002, temperature: 300, friction: 1.0},driver 不给 integrator;
补丁做完、组件都挂上之后才建积分器(2026-12-24)。
ML/MM 里不要直接把模型当慢力(里面有键振动),用补丁 subtract_region_mm 让慢力组只剩"模型 − 区域内 MM"。
与 λ 一起用(MM → ML/MM 的自由能):模型的 weight 和 subtract_region_mm 的 parameter 写同一个名字,慢力 = λ·(模型 − 区域内 MM)(2026-12-24)。
"""
from __future__ import annotations

import math
import os

# 不产生力,只在每步开头改坐标、速度或盒子
_NO_FORCE = {"AndersenThermostat", "CMMotionRemover", "MonteCarloAnisotropicBarostat", "MonteCarloBarostat", "MonteCarloFlexibleBarostat",
             "MonteCarloMembraneBarostat"}


def groups(system) -> dict:
    """{力组: [力的名字…]};倒空间另有力组的也算上,名字后面写 (reciprocal)。"""
    out = {}
    for f in system.getForces():
        if type(f).__name__ in _NO_FORCE:
            continue
        r = f.getReciprocalSpaceForceGroup() if hasattr(f, "getReciprocalSpaceForceGroup") else -1
        out.setdefault(f.getForceGroup(), []).append(f.getName())
        if r >= 0 and r != f.getForceGroup():
            out.setdefault(r, []).append(f.getName() + " (reciprocal)")
    return out


def plan(system, slow, every: int) -> list:
    """[(力组, 每个外步算几次)…],慢的在前。"""
    have = groups(system)
    slow = [slow] if isinstance(slow, int) and not isinstance(slow, bool) else list(slow)
    missing = [g for g in slow if g not in have]
    if not slow or missing or len(set(slow)) != len(slow):
        raise ValueError(f"mts: slow must list force groups of the System {sorted(have)}; got {slow}")
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError(f"mts: every must be an int >= 1; got {every!r}")
    fast = sorted(set(have) - set(slow))
    if not fast:
        raise ValueError("mts: every force group is slow; nothing is left for the inner steps")
    return [(g, 1) for g in sorted(slow)] + [(g, every) for g in fast]


def _check(every, step_ps, temperature, friction):
    num = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError(f"mts: every must be an int >= 1; got {every!r}")
    if not num(step_ps) or step_ps <= 0:
        raise ValueError(f"mts: step_ps must be > 0; got {step_ps!r}")
    if (temperature is None) != (friction is None):
        raise ValueError("mts: give temperature and friction together, or neither (constant energy)")
    if temperature is not None and not (num(temperature) and temperature >= 0 and num(friction) and friction >= 0):
        raise ValueError(f"mts: temperature and friction must be numbers >= 0; got {temperature!r}, {friction!r}")


def parse(spec) -> dict:
    """组合配置的 mts 段 → integrator() 的参数。力组在不在 System 里要等力都加完,由 integrator() 查。"""
    known, need = {"slow", "every", "step_ps", "temperature", "friction"}, {"slow", "every", "step_ps"}
    if not isinstance(spec, dict) or set(spec) - known or need - set(spec):
        raise ValueError(f"mts: needs {sorted(need)}, optional ['friction', 'temperature']; got {spec!r}")
    slow = spec["slow"] if isinstance(spec["slow"], list) else [spec["slow"]]
    if not slow or any(isinstance(g, bool) or not isinstance(g, int) for g in slow) or len(set(slow)) != len(slow):
        raise ValueError(f"mts: slow must list force groups; got {spec['slow']!r}")
    out = {**{k: spec[k] for k in ("every", "step_ps")}, **{k: spec.get(k) for k in ("temperature", "friction")}}
    _check(**out)
    return {"slow": sorted(slow), **{k: v for k, v in out.items() if v is not None}}


def record(system, spec) -> dict:
    """这个 System 上最终的分法:每个力组有哪些力、一个外步算几次。`molink run` 打印它,并作为续跑身份的一部分。"""
    have = groups(system)
    return {"type": "MTSIntegrator" if spec.get("temperature") is None else "MTSLangevinIntegrator", **spec,
            "outer_step_ps": spec["every"] * spec["step_ps"],
            "groups": [{"group": g, "evaluations_per_step": n, "forces": have[g]} for g, n in plan(system, spec["slow"], spec["every"])]}


def record_text(rec) -> str:
    return (f"mts: 1 step = {rec['every']} inner steps of {rec['step_ps'] * 1e3:g} fs = {rec['outer_step_ps'] * 1e3:g} fs ({rec['type']}); "
            + "; ".join(f"group {g['group']} x{g['evaluations_per_step']}: {', '.join(g['forces'])}" for g in rec["groups"]))


def notes(spec, components, patches) -> list:
    """模型与它的区域 MM 扣除项不同频的写法。总势照样对,只是没有收益或容易发散,所以只提示。"""
    slow, out = set(spec["slow"]), []
    comp = {}
    for c in components:
        if not c.get("observe_only"):
            comp.setdefault((c.get("instance") or {}).get("force_group") or 0, []).append(c)
    sub = {p.get("force_group") for p in patches or () if p.get("op") == "subtract_region_mm"}
    for g in sorted(sub):
        if g not in comp:
            out.append(f"force group {g} has the subtracted region MM but no component: the model runs in another group")
        elif g not in slow:
            out.append(f"force group {g} (model minus region MM) is not slow: it runs at every inner step")
    for g in sorted(slow - sub):
        ids = [c["id"] for c in comp.get(g, ()) if os.path.basename(c["manifest"]).split(".")[0] == "jax_mlp"]
        if ids:
            out.append(f"slow force group {g} holds {', '.join(ids)} without subtract_region_mm: the bond vibrations of a full model are then "
                       f"integrated with {spec['every'] * spec['step_ps'] * 1e3:g} fs (fine for a delta model)")
    return out


def integrator(system, slow, every: int, step_ps: float, temperature: float | None = None, friction: float | None = None):
    """step_ps:内步长(快力的)。给 temperature(K)与 friction(1/ps)= Langevin;都不给 = NVE。"""
    import openmm.unit as u
    from openmm.mtsintegrator import MTSIntegrator, MTSLangevinIntegrator
    levels = plan(system, slow, every)
    _check(every, step_ps, temperature, friction)
    dt = every * step_ps * u.picoseconds
    if temperature is None:
        return MTSIntegrator(dt, levels)
    return MTSLangevinIntegrator(temperature * u.kelvin, friction / u.picosecond, dt, levels)
