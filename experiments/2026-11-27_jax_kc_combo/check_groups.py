"""A0.3 / A2 / A3.1 取证脚本(GPU 侧,不 import jax;180)。

照 `molink run` 的同一接线(combo_driver.build + molink.forces.attach)建组合 System,开 mixed CUDA
Context(3 个,估 JAX 组的 Context 间噪声),另开两个只含 OpenMM 原生 bias 的 Context(double 参照、
mixed 噪声)。对两个构型(driver 初始;自身 Verlet MD 200 步后)分别读:
  group 1(JAX + 零参数 NB)、group 2(bias)、全部组、各组单独求和(重复 ≥5 次估噪声)。
再做 A3.1:setParameter 把 kd0 ×3,下一次求值读 group 1 / group 2,原生 double / mixed 同步改参。
全部数值存 npz,判定在 judge.py(float64 参照由 jax_ref.py 在 CPU 上算)。

用法(环境变量同 combo_driver):
  check_groups.py --bias K2/bias.json --mode fused --instance instance.json --out groups_fused.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bias", required=True)
    ap.add_argument("--mode", required=True, choices=["fused", "unfused", "native", "none"])
    ap.add_argument("--instance", required=True, help="jax_mlp 实例配置 JSON")
    ap.add_argument("--manifest", default="/home/ruigengji/molink/molink/forces/manifests/jax_mlp.yaml")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=6, help="全部组重复求值次数(≥5)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import openmm as mm
    import openmm.unit as u
    import combo_driver
    from molink.forces import attach
    from molink.manifest import load_manifest

    bias = json.load(open(a.bias))
    os.environ["MOLINK_COMBO_MODE"] = a.mode
    os.environ["MOLINK_COMBO_BIAS"] = os.path.abspath(a.bias)
    m = load_manifest(a.manifest)
    instance = json.load(open(a.instance))
    bundle = combo_driver.build(m, instance)
    system = bundle["system"]
    idx = attach(system, m, instance, validate=False)
    kj = u.kilojoule_per_mole
    kjm = u.kilojoule_per_mole / u.nanometer
    plat = mm.Platform.getPlatformByName("CUDA")

    def ctx():
        integ = mm.VerletIntegrator(0.0005 * u.picosecond)
        return mm.Context(system, integ, plat, {"Precision": "mixed"})

    # 原生参照:只含 bias 的 System(与 group 2 同一套 CV)
    nat = mm.System()
    for i in range(system.getNumParticles()):
        nat.addParticle(system.getParticleMass(i))
    for f in combo_driver.native_bias_forces(bias, group=2):
        nat.addForce(f)
    c2d = mm.Context(nat, mm.VerletIntegrator(0.0005 * u.picosecond), plat, {"Precision": "double"})
    c2m = mm.Context(nat, mm.VerletIntegrator(0.0005 * u.picosecond), plat, {"Precision": "mixed"})

    ctxs = [ctx() for _ in range(3)]

    def setp(c, x, box):
        c.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        c.setPositions(np.asarray(x, float) * u.nanometer)

    def ef(c, groups=None):
        st = (c.getState(getEnergy=True, getForces=True) if groups is None
              else c.getState(getEnergy=True, getForces=True, groups=groups))
        return (st.getPotentialEnergy().value_in_unit(kj),
                np.array(st.getForces().value_in_unit(kjm)))

    box = np.asarray(bundle["box"], float)
    x0 = np.asarray(bundle["positions"], float)
    out = {"mode": a.mode, "force_indices": json.dumps(idx), "K": bias["K"]}
    groups_present = sorted({system.getForce(i).getForceGroup() for i in range(system.getNumForces())})
    out["groups_present"] = json.dumps(groups_present)
    print(f"[{a.mode}] system forces: {[(i, type(system.getForce(i)).__name__, system.getForce(i).getForceGroup()) for i in range(system.getNumForces())]}", flush=True)

    for c in ctxs:
        setp(c, x0, box)
    for c in (c2d, c2m):
        setp(c, x0, box)

    def dump(tag, x):
        out[f"x_{tag}"] = np.asarray(x, float)
        for c in ctxs:
            setp(c, x, box)
        # JAX 组:3 个 Context 估噪声;group 2;全部组重复;各组单独
        for k, c in enumerate(ctxs):
            e, f = ef(c, groups={1})
            out[f"E1_{tag}_{k}"], out[f"F1_{tag}_{k}"] = e, f
        e2, f2 = ef(ctxs[0], groups={2}) if a.mode != "none" else (0.0, np.zeros_like(np.asarray(x, float)))
        out[f"E2_{tag}"], out[f"F2_{tag}"] = e2, f2
        es, fs = [], []
        for _ in range(a.repeats):
            e, f = ef(ctxs[0])
            es.append(e)
            fs.append(f)
        out[f"Eall_{tag}"], out[f"Fall_{tag}"] = es[0], fs[0]
        out[f"Eall_rep_{tag}"] = np.array(es)
        out[f"Fall_rep_{tag}"] = np.array(fs)
        for g in groups_present:
            out[f"eg{g}_{tag}"], out[f"fg{g}_{tag}"] = ef(ctxs[0], groups={g})
        for c, key in ((c2d, "2d"), (c2m, "2m")):
            setp(c, x, box)
            if a.mode != "none":
                for gname in [gg["name"] for gg in bias["globals"]]:
                    c.setParameter(gname, ctxs[0].getParameter(gname))
            out[f"E{key}_{tag}"], out[f"F{key}_{tag}"] = ef(c, groups={2})
        print(f"[{a.mode}] {tag}: E1 {out[f'E1_{tag}_0']:.8f} E2 {e2:.8f} Eall {es[0]:.8f} ref2d {out[f'E2d_{tag}']:.8f}", flush=True)

    t0 = time.time()
    dump("initial", x0)

    integ = ctxs[0].getIntegrator()
    integ.step(a.steps)
    x1 = np.asarray(ctxs[0].getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
    out["x_after_md_pos"] = "MD 200 步后由 ctx0 读回"
    dump("md", x1)
    out["md_seconds"] = time.time() - t0

    # A3.1:kd0 ×3(组合 Context 与两个原生参照同步改);none 臂没有 bias 参数,跳过
    if a.mode != "none":
        g = "kd0"
        if not any(gg["name"] == g for gg in bias["globals"]):
            g = bias["globals"][0]["name"]
        old = ctxs[0].getParameter(g)
        for c in ctxs + [c2d, c2m]:
            c.setParameter(g, 3.0 * old)
        out["param_name"], out["param_old"] = g, old
        e1, f1 = ef(ctxs[0], groups={1})
        out["E1_param"], out["F1_param"] = e1, f1
        if a.mode != "none":
            out["E2_param"], out["F2_param"] = ef(ctxs[0], groups={2})
        setp(c2d, x1, box)
        c2d.setParameter(g, 3.0 * old)
        out["E2d_param"], out["F2d_param"] = ef(c2d, groups={2})
        setp(c2m, x1, box)
        c2m.setParameter(g, 3.0 * old)
        out["E2m_param"], out["F2m_param"] = ef(c2m, groups={2})
        for k, c in enumerate(ctxs):
            out[f"E1p_{k}"], out[f"F1p_{k}"] = ef(c, groups={1})
        print(f"[{a.mode}] param {g} {old} -> {3 * old}: E1 {e1:.8f} E2 {out.get('E2_param')} ref2d {out['E2d_param']:.8f}", flush=True)

    np.savez(a.out, **out)
    print(f"[{a.mode}] wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
