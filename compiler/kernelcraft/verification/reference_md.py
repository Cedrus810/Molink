"""CPU float64 参考 MD(批次 4 对照用;04 §2.1 轨道 A 的整步形态)。

与执行器同一计划语义,但全部用 CPU oracle 计算、与 CUDA 不共享代码:
  boot:F(x0)
  每 step:observer 读 x_t → v½ = v + dt/2·F/m → x' = x + dt·v½
          → 力块 F' = Σ 力类算子(x')(能量按算子表序求和)→ v' = v½ + dt/2·F'/m
record 键与执行器一致:energy_total@t+1、kinetic_energy@t+1(½Σm|v'|²,
与 energy_total 同一时刻)、cv_value.<名>@t+1、rmsd.<名>@t。
"""
from __future__ import annotations

import numpy as np

from ..operators import oracle

_FORCE = ("harmonic_bond", "lj_cutoff", "cv_distance_bias", "cv_contact_bias")


def run_reference(spec, masses, positions, velocities, nsteps, record_every=1,
                  refs=None, base_dir=None):
    sysd = spec["system"]
    box = sysd["box"] if sysd["pbc"] else None
    bonds = sysd["topology"]["bonds"]
    dt = float(spec["integrator"]["dt_ps"])
    inv_m = (1.0 / np.asarray(masses, dtype=np.float64))[:, None]
    fops = [o for o in spec["operators"] if o["type"] in _FORCE]
    obs = [o for o in spec["operators"] if o["type"] == "rmsd_observer"]

    def force_block(x):
        f = np.zeros_like(x)
        e = 0.0
        recs = {}
        for o in fops:
            out = oracle.evaluate(o["type"], o["params"], x, box=box, bonds=bonds,
                                  base_dir=base_dir)
            f += out["forces"]
            e += out["energy"]
            for k, v in out["records"].items():
                recs[f"{k}.{o['name']}@t+1"] = v
        return f, e, recs

    x = np.array(positions, dtype=np.float64)
    v = np.array(velocities, dtype=np.float64)
    f, _e, _r = force_block(x)
    rows = {}
    for s in range(nsteps):
        orec = {}
        for o in obs:
            p = dict(o["params"])
            if refs and o["name"] in refs:
                p["ref_file"] = refs[o["name"]]
            out = oracle.evaluate("rmsd_observer", p, x, base_dir=base_dir)
            orec[f"rmsd.{o['name']}@t"] = out["records"]["rmsd"]
        vh = v + 0.5 * dt * f * inv_m
        x = x + dt * vh
        f, e, recs = force_block(x)
        v = vh + 0.5 * dt * f * inv_m
        if (s + 1) % record_every == 0:
            kin = 0.5 * float(np.sum(np.asarray(masses, dtype=np.float64)[:, None] * v * v))
            row = {"energy_total@t+1": e, "kinetic_energy@t+1": kin, **recs, **orec}
            for k, val in row.items():
                rows.setdefault(k, []).append(val)
    return {"records": {k: np.asarray(v_) for k, v_ in rows.items()},
            "final": {"positions": x, "velocities": v, "forces": f}}
