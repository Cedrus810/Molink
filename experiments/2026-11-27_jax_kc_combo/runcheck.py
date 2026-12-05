"""A3 的运行核对工具(180,GPU;不 import jax)。三个子命令:

  runcheck.py csv DIR_A DIR_B
      逐行比较两个 `molink run` 输出的 energies.csv(记录步),报每列最大差与是否逐位相同。
  runcheck.py readback DIR --out NPZ [--set-k NAME,FACTOR]
      按 combo_driver 的接线建 Context,载入 DIR/checkpoint.chk,读回坐标、盒、分组能量/力、
      全局参数值,存 NPZ;给了 --set-k 则先 setParameter(NAME, FACTOR×当前值)再把 checkpoint 写回
      DIR/checkpoint.chk(原文件备份为 checkpoint.chk.bak)。
  runcheck.py cmp NPZ_A NPZ_B
      逐位比较两份 readback(坐标 ==;能量/力报最大差)。

环境变量同 combo_driver(MOLINK_COMBO_MODE / MOLINK_COMBO_BIAS / MOLINK_COMBO_KC_MODULE)。
"""
import argparse
import json
import os
import sys

import numpy as np


def read_csv(dirs):
    rows = []
    for d in dirs:
        with open(os.path.join(d, "energies.csv")) as fh:
            lines = fh.read().splitlines()
        rows.append(lines)
    n = min(len(rows[0]), len(rows[1]))
    print(f"rows: {len(rows[0])} vs {len(rows[1])} (比较前 {n})")
    ident = rows[0] == rows[1]
    print(f"逐位相同(整份文件): {ident}")
    maxd = {}
    for a, b in zip(rows[0][1:n], rows[1][1:n]):
        fa, fb = a.split(","), b.split(",")
        for col, (x, y) in enumerate(zip(fa[2:], fb[2:])):
            if x and y:
                dd = abs(float(x) - float(y))
                name = ["potential", "kinetic", "total", "module"][col]
                maxd[name] = max(maxd.get(name, 0.0), dd)
    for k, v in maxd.items():
        print(f"  每行最大差 {k}: {v:.3g}")
    return 0


def do_readback(a):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import openmm as mm
    import openmm.unit as u
    import combo_driver
    from molink.forces import attach
    from molink.manifest import load_manifest

    m = load_manifest("/home/ruigengji/molink/molink/forces/manifests/jax_mlp.yaml")
    instance = json.load(open(a.instance))
    bundle = combo_driver.build(m, instance)
    system = bundle["system"]
    attach(system, m, instance, validate=False)
    integ = mm.VerletIntegrator(0.0005 * u.picosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    with open(os.path.join(a.dir, "checkpoint.chk"), "rb") as fh:
        ctx.loadCheckpoint(fh.read())
    st = ctx.getState(getPositions=True)
    x = np.array(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    bv = st.getPeriodicBoxVectors()
    out = {"x": x, "box": np.array([[v.x, v.y, v.z] for v in bv])}
    kj, kjm = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
    allst = ctx.getState(getEnergy=True, getForces=True)
    out["E_all"] = allst.getPotentialEnergy().value_in_unit(kj)
    out["F_all"] = np.array(allst.getForces().value_in_unit(kjm))
    for g in sorted({system.getForce(i).getForceGroup() for i in range(system.getNumForces())}):
        s = ctx.getState(getEnergy=True, getForces=True, groups={g})
        out[f"E_g{g}"] = s.getPotentialEnergy().value_in_unit(kj)
        out[f"F_g{g}"] = np.array(s.getForces().value_in_unit(kjm))
    bias = json.load(open(os.environ.get("MOLINK_COMBO_BIAS", "/dev/null"))) if os.environ.get("MOLINK_COMBO_BIAS") else {"globals": []}
    for gg in bias["globals"]:
        out[f"p_{gg['name']}"] = ctx.getParameter(gg["name"])
    if a.set_k:
        name, factor = a.set_k.split(",")
        old = ctx.getParameter(name)
        ctx.setParameter(name, float(factor) * old)
        tmp = os.path.join(a.dir, "checkpoint.chk")
        bak = tmp + ".bak"
        if not os.path.isfile(bak):
            os.rename(tmp, bak)
        with open(tmp, "wb") as fh:
            fh.write(ctx.createCheckpoint())
        out[f"p_{name}"] = ctx.getParameter(name)
        print(f"setParameter {name}: {old} -> {ctx.getParameter(name)};checkpoint 写回 {tmp}(备份 {bak})", flush=True)
    if a.state_step is not None:
        out["step"] = a.state_step
    np.savez(a.out, **out)
    print(f"readback {a.dir}: step(csv/state) E_all {out['E_all']!r} max|F| {np.abs(out['F_all']).max():.6g} -> {a.out}", flush=True)
    return 0


def cmp_npz(pa, pb):
    A, B = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
    ident = np.array_equal(A["x"], B["x"])
    print(f"坐标逐位相同: {ident};max|dx| {np.abs(A['x'] - B['x']).max():.3g}")
    for k in A.files:
        if k.startswith(("E_", "F_", "p_")):
            a, b = float(A[k]) if A[k].ndim == 0 else np.asarray(A[k], float), (float(B[k]) if B[k].ndim == 0 else np.asarray(B[k], float))
            if isinstance(a, float):
                print(f"  {k}: {a!r} vs {b!r} -> {'bitwise' if a == b else f'diff {abs(a - b):.3g}'}")
            else:
                print(f"  {k}: max|d| {np.abs(a - b).max():.3g} (bitwise: {np.array_equal(a, b)})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("csv")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p = sub.add_parser("readback")
    p.add_argument("dir")
    p.add_argument("--out", required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--set-k", default=None, dest="set_k")
    p.add_argument("--state-step", type=int, default=None, dest="state_step")
    p = sub.add_parser("cmp")
    p.add_argument("npz_a")
    p.add_argument("npz_b")
    a = ap.parse_args()
    if a.cmd == "csv":
        return read_csv([a.dir_a, a.dir_b])
    if a.cmd == "readback":
        sp = os.path.join(a.dir, "state.json")
        a.state_step = int(json.load(open(sp))["step"]) if os.path.isfile(sp) else None
        return do_readback(a)
    return cmp_npz(a.npz_a, a.npz_b)


if __name__ == "__main__":
    sys.exit(main())
