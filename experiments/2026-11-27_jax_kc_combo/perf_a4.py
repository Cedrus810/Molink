"""A4 计时(docs/PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md §A4;用户 2026-11-27 "跑一下")。

water306 + pair_mlp(JaxForce,group 1)上,KERNELCRAFT bias(group 2)的每步附加成本。臂:
  none     只有 JAX 势(+ 零参数 NonbondedForce,只为邻居表)
  kcu_K    KERNELCRAFT 不融合计划(abi.module)
  kcf_K    KERNELCRAFT 融合计划
  omm_K    OpenMM 原生 CustomBondForce / CustomCVForce
K = CV 总数(K//2 distance + K-K//2 contact,同 DHFR md_perf.py),计划由 make_bias.py --total 导出(--biasdir/perf_K<K>/)。
协议同 experiments/2026-11-20_md_force_region/md_perf.py:每轮打乱顺序各跑 --steps 步,墙钟以 getState(getVelocities)
括住;与 none 配对求差,bootstrap 95% 区间。积分器同 combo_driver(Verlet 0.5 fs,NVE,CUDA mixed)。
计时前核对(同 md_perf.py):先让 none 臂跑 --warmup 步,把它的坐标、速度设给所有臂(初始构型上 bias 力为 0,
一阶界退化为 0,见 RESULTS A2;换到 MD 后构型),kc*_K 与 omm_K 的 group 2 能量差 ≤ 2 × √3·2⁻²⁴·max|x|·Σ‖F_i‖,
不过就停。之后各臂再预热 --warmup 步。另记建 Context、第一次力评估时间,建完全部 Context 后本进程的 GPU 显存。
不可续跑(短跑,从头重跑)。
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--biasdir", required=True, help="含 perf_K<K>/bias.json 的目录")
    ap.add_argument("--model-dir", required=True, help="pair_mlp 导出目录(本卡架构的 model.pjrt)")
    ap.add_argument("--kc-module", required=True)
    ap.add_argument("--K", type=int, nargs="+", default=[2, 8, 32])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--none-copies", type=int, default=1,
                    help="只有 JAX 的臂建几个 Context(none, none2, ...;量 Context 之间的固定差,用户 2026-11-27 \"可以\")")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "perf_a4.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    t_import = time.time()
    import openmm as mm
    import openmm.unit as u
    from molink.jaxmlp import force as jf
    import combo_driver
    jf._load_plugins()   # OPENMM_KOKKOS_PLUGIN_DIR(MOLINKForce 的 CUDA kernel),只装一次
    t_import = time.time() - t_import

    ph = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
    c = np.load(f"{ph}/cfg.npz")
    o = np.load(f"{ph}/omm.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    boxv = np.asarray(c["cubic/box"], float)
    pos0 = np.asarray(o["md/pos"], float)
    meta_m = jf.read_meta(a.model_dir)
    biases = {K: json.load(open(os.path.join(a.biasdir, f"perf_K{K}", "bias.json"))) for K in a.K}
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START water306 {len(sym)} atoms; host {os.uname().nodename}; openmm {mm.__version__}; K {a.K}; rounds "
        f"{a.rounds} x {a.steps} steps, warmup {a.warmup}; model {a.model_dir} arch {meta_m.get('arch')}; "
        f"imports {t_import:.1f} s")
    for K in a.K:
        b = biases[K]
        nd = sum(1 for x in b["cv"] if x["type"] == "distance")
        log(f"K={K}: {nd} distance + {len(b['cv']) - nd} contact; plans {b['plans']}")

    def make_system(arm):
        s = mm.System()
        for x in sym:
            s.addParticle({"H": 1.008, "O": 15.999}[x])
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in boxv])
        s.addForce(jf.zero_nonbonded(len(sym), float(meta_m["rcut_nm"]), True))
        s.addForce(jf.JaxForce(a.model_dir, force_group=1))
        if not arm.startswith("none"):
            kind, K = arm.split("_")
            mode = {"kcu": "unfused", "kcf": "fused", "omm": "native"}[kind]
            for f in combo_driver.build_bias_forces(biases[int(K)], mode, a.kc_module, group=2):
                s.addForce(f)
        return s

    names = ["none"] + [f"none{i}" for i in range(2, a.none_copies + 1)] + [f"{k}_{K}" for K in a.K for k in ("kcu", "kcf", "omm")]
    meta = {"import_s": t_import, "context_s": {}, "first_eval_s": {}}
    ctxs = {}
    for nme in names:
        t = time.time()
        ctx = mm.Context(make_system(nme), mm.VerletIntegrator(0.0005 * u.picosecond), plat, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in boxv])
        ctx.setPositions(pos0 * u.nanometer)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
        meta["context_s"][nme] = time.time() - t
        t = time.time()
        ctx.getState(getEnergy=True, getForces=True)
        meta["first_eval_s"][nme] = time.time() - t
        ctxs[nme] = ctx
        log(f"built {nme}: Context {meta['context_s'][nme]:.2f} s, first evaluation {meta['first_eval_s'][nme]:.3f} s")
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout
        meta["gpu_mem_all_contexts"] = [ln for ln in q.splitlines() if ln.split(",")[0].strip() == str(os.getpid())]
    except Exception as e:  # noqa: BLE001 - 记录用,不影响计时
        meta["gpu_mem_all_contexts"] = repr(e)
    log(f"GPU memory of this process with all {len(names)} Contexts: {meta['gpu_mem_all_contexts']}")

    # 计时前核对:none 臂跑 warmup 步 → 共同的 MD 后构型
    ctxs["none"].getIntegrator().step(a.warmup)
    st = ctxs["none"].getState(getPositions=True, getVelocities=True)
    x, v = st.getPositions(), st.getVelocities()
    for nme in names:
        ctxs[nme].setPositions(x)
        ctxs[nme].setVelocities(v)
    kj = u.kilojoule_per_mole
    ok = True
    for K in a.K:
        so = ctxs[f"omm_{K}"].getState(getEnergy=True, getForces=True, getPositions=True, groups={2})
        eo = so.getPotentialEnergy().value_in_unit(kj)
        fo = np.array(so.getForces().value_in_unit(kj / u.nanometer))
        xa = np.array(so.getPositions().value_in_unit(u.nanometer))
        bound = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(xa).max()) * float(np.linalg.norm(fo, axis=1).sum())
        for kind in ("kcu", "kcf"):
            e = ctxs[f"{kind}_{K}"].getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(kj)
            good = abs(e - eo) <= 2 * bound
            ok = ok and good
            log(f"check K={K} {kind} vs omm: group-2 energy {e:.10g} / {eo:.10g}, |dE| {abs(e - eo):.3g} "
                f"(2 x bound {2 * bound:.3g}) {'OK' if good else 'DIFFERENT'}")
    if not ok:
        raise SystemExit("KERNELCRAFT and OpenMM-native bias energies differ before timing")

    for nme in names:
        ctxs[nme].getIntegrator().step(a.warmup)
        ctxs[nme].getState(getVelocities=True)
    log("warmup done")
    rng = random.Random(20261127)
    ms = {nme: [] for nme in names}
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for nme in order:
            ctx = ctxs[nme]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(a.steps)
            ctx.getState(getVelocities=True)
            ms[nme].append(1e3 * (time.perf_counter() - t) / a.steps)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{x} {ms[x][-1]:.4f}" for x in names))
    boot = np.random.default_rng(20261127)
    summary = {}
    refv = np.array(ms["none"])
    for nme in names:
        vv = np.array(ms[nme])
        d = vv - refv
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        summary[nme] = {"median_ms": float(np.median(vv)),
                        "vs_none_ms": [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        log(f"{nme:8s} median {np.median(vv):.4f} ms/step  vs none {d.mean() * 1e3:+.1f} "
            f"[{np.percentile(bs, 2.5) * 1e3:+.1f}, {np.percentile(bs, 97.5) * 1e3:+.1f}] us")
    json.dump({"args": vars(a), "ms": ms, "summary": summary, "meta": meta},
              open(os.path.join(a.out, "perf_a4.json"), "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
