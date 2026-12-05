"""A0.1 bias 计划导出(docs/PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md §A0)。

体系:water306(`experiments/2026-11-19_dpa4_molink_run/water306_driver.py` 的构型:phaseA 的 MD 后构型,
306 原子水,立方盒 1.5 nm)。选法:K 个 O–O distance + K 个 O 组对 O 组 contact(r0 0.5 nm、p 6,同 DHFR)。
d0、c0 取初始构型上的值,**不加** DHFR 那样的 +0.1 nm(计划硬约束:pair_mlp 的 max|F| 约 168,
Verlet 0.5 fs NVE 扛不住大初始力)。k 默认:distance 50.0+c,contact 2.0+c(同 DHFR),写进 bias.json。

每个 K 导出 fuse=False 与 fuse=True 两份文本计划(force_region.export + write_module_plan),
记发射数、kernel 数、explain["backend_choice"]。backend_choice 的 cost_consts 用 11-22 D6 在 2080 Ti 上的标定
缓存(ABI 11;当前库 ABI 12,常数只增函数不改时序,记入日志);openmm_native 用 DHFR 实测的每 CV ≈12 µs 线性
外推(给定,未实测)。

用法(181 CPU):make_bias.py --out <dir>/K2 --k 2
输出:plan_unfused.txt、plan_fused.txt、*.explain.json、bias.json、make_bias.log
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = "/home/ruigengji/molink"
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
CALIB = os.path.join(ROOT, "experiments/2026-11-22_md2_foundation/d6_cache/"
                     "NVIDIA-GeForce-RTX-2080-Ti_68_7.5_615.71.09_11.json")
sys.path.insert(0, os.path.join(ROOT, "compiler"))

RC = 0.5   # contact r0(nm),同 DHFR
P = 6


def load_state():
    c = np.load(f"{PHASEA}/cfg.npz")
    o = np.load(f"{PHASEA}/omm.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    pos = np.array(o["md/pos"], float)
    bv = np.array(c["cubic/box"], float)          # [3,3] 行向量
    box = np.array([bv[0][0], bv[1][1], bv[2][2]])  # 正交盒边长
    assert abs(bv[0][1]) + abs(bv[0][2]) + abs(bv[1][0]) + abs(bv[1][2]) + abs(bv[2][0]) + abs(bv[2][1]) == 0
    return sym, pos, box


def min_image(d, box):
    return d - box * np.round(d / box)


def pick_cvs(sym, pos, box, k, log, nd=None, nc=None):
    """K 个 distance(O–O 对)+ K 个 contact(3 个 O 的组 × 3 个 O 的组),确定性选法。"""
    O = [idx for idx, s in enumerate(sym) if s == "O"]
    n = len(O)
    dists = []
    nd = k if nd is None else nd
    nc = k if nc is None else nc
    for c in range(nd):
        i, j = O[(5 * c) % n], O[(5 * c + 2) % n]
        assert i != j
        d0 = float(np.linalg.norm(min_image(pos[i] - pos[j], box)))
        dists.append({"type": "distance", "i": int(i), "j": int(j),
                      "k": 50.0 + c, "d0": d0, "g": f"kd{c}"})
    contacts = []
    for t in range(nc):
        a = [O[(7 * t + 1) % n], O[(7 * t + 2) % n], O[(7 * t + 3) % n]]
        b = [O[(7 * t + 5) % n], O[(7 * t + 6) % n], O[(7 * t + 7) % n]]
        assert len(set(a)) == 3 and len(set(b)) == 3 and not (set(a) & set(b)), (a, b)
        c0 = 0.0
        for p in a:
            for q in b:
                r = float(np.linalg.norm(min_image(pos[p] - pos[q], box)))
                c0 += 1.0 / (1.0 + (r / RC) ** P)
        contacts.append({"type": "contact", "a": [int(x) for x in a], "b": [int(x) for x in b],
                         "r0": RC, "p": P, "k": 2.0 + t, "c0": c0, "g": f"kc{t}"})
    log(f"CV 选法:distance O[(5c)%{n}]–O[(5c+2)%{n}] c=0..{nd - 1};contact "
        f"O[(7t+1..3)%{n}] × O[(7t+5..7)%{n}] t=0..{nc - 1}")
    log("distance: " + ", ".join(f"({d['i']},{d['j']}) d0={d['d0']:.4f} k={d['k']}" for d in dists))
    log("contact:  " + ", ".join(f"{d['a']}x{d['b']} c0={d['c0']:.4f} k={d['k']}" for d in contacts))
    return dists, contacts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--total", action="store_true",
                    help="A4(2026-11-27):K = CV 总数,K//2 个 distance + K-K//2 个 contact(同 DHFR md_perf.py);"
                         "不给时 = K 个 distance + K 个 contact(A0–A3 用的)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "make_bias.log"), "w")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import os as _os
    log(f"machine={_os.uname().nodename} date={time.strftime('%F %T %Z')} python={sys.version.split()[0]} numpy={np.__version__}")

    from kernelcraft.runtime import force_region

    sym, pos, box = load_state()
    n = len(pos)
    nd, nc = (a.k // 2, a.k - a.k // 2) if a.total else (a.k, a.k)
    log(f"K={a.k} total={a.total}: {nd} distance + {nc} contact")
    dists, contacts = pick_cvs(sym, pos, box, a.k, log, nd, nc)

    ops, globals_map, cvs = [], {}, []
    for d in dists:
        ops.append({"name": d["g"], "type": "cv_distance_bias", "kind": "force_provider",
                    "params": {"i": d["i"], "j": d["j"], "k": d["k"], "d0": d["d0"]},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        globals_map[f"{d['g']}.k"] = d["g"]
        cvs.append(d)
    for t in contacts:
        ops.append({"name": t["g"], "type": "cv_contact_bias", "kind": "force_provider",
                    "params": {"group_a": {"indices": t["a"]}, "group_b": {"indices": t["b"]},
                               "r0": t["r0"], "p": t["p"], "k": t["k"], "c0": t["c0"]},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        globals_map[f"{t['g']}.k"] = t["g"]
        cvs.append(t)
    spec = {
        "schema_version": "0", "run_identity": {"run_id": f"combo-water306-k{a.k}"},
        "system": {"n_particles": n, "pbc": True, "box": box.tolist(),
                   "topology": {"bonds": [], "exclusions": "1-2"},
                   "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
        "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                     "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
        "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.0005},
        "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes",
                                                   "write_counts")},
                      "determinism_level": "run_to_run"},
        "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                       "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                       "compare_intermediates": True},
    }

    consts = json.load(open(a.calib))["consts"]
    log(f"cost_consts 来自 {a.calib}(身份 {json.load(open(a.calib))['identity']},ABI 11;"
        f"当前库 ABI 12:ABI 12 只新增 torsion 算子,不改既有 kernel 时序)")
    # openmm_native 预测:DHFR 实测 K=2/8/32 个 CV → +5.3/68/391 µs,近线性 ≈12 µs/CV(给定,未实测)
    alt = {"openmm_native": 12.0 * len(cvs)}
    plans = {}
    for fuse in (False, True):
        t0 = time.time()
        r = force_region.export(copy.deepcopy(spec), fuse=fuse, globals_map=globals_map,
                                cost_consts=consts, alternatives=alt, module_overhead_us=4.4)
        tag = "fused" if fuse else "unfused"
        path = os.path.join(a.out, f"plan_{tag}.txt")
        force_region.write_module_plan(r, path)
        json.dump(r["explain"], open(path.replace(".txt", ".explain.json"), "w"), indent=1, ensure_ascii=False)
        bc = r["explain"].get("backend_choice", {})
        log(f"export fuse={fuse}: {time.time() - t0:.2f} s; 发射 {len(r['launches'])}, "
            f"kernels {r['explain']['kernels_per_region']}, globals {len(r['globals'])}, "
            f"backend_choice.chosen={bc.get('chosen')!r}, why={bc.get('why')!r}")
        plans[tag] = os.path.abspath(path)

    bias = {"K": a.k, "n_atoms": n, "box": box.tolist(), "cv": cvs,
            "globals": [{"name": c["g"], "default": c["k"]} for c in cvs],
            "plans": {t: plans[t] for t in ("unfused", "fused")},
            "phasea": PHASEA, "rcut_jax_nm": 0.5}
    json.dump(bias, open(os.path.join(a.out, "bias.json"), "w"), indent=1)
    log(f"bias.json 写入 {os.path.join(a.out, 'bias.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
