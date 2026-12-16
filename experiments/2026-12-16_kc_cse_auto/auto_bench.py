"""P1.3(2026-12-16;用户:"自己顺着补代码去"):二面角共享模板接进 cost model 后的自动选择,对照强制 batch / 强制共享。

1. 在当前 GPU 上标定(cost.calibrate,含新的 tsh 与加大点的 tors),常数表存 OUT/consts.json。
2. 规模:C2(20 个成员 / 8 个唯一,tests/md/test_torsion.py 的形状)与 M = 64、512、4096 个唯一二面角 × φ / cos / sin
   三个偏置(12-08 kernel_bench 的做法,随机 4 原子组、种子固定;体系是测试用的小体系,原子写冲突偏重)。
3. 每个规模导出三份计划:batch(torsion_cse=False)、shared(True)、auto("auto",cost_consts = 上面的常数表)。
   记 auto 的选择、两种模板的预测与理由(explain.cse.choice)、实际求值次数(explain.cse.lowered)。
4. 数值:shared 与 batch 的能量相对差、力差;auto 的计划与它所选那份计划相同(launches 逐项相等),结果之差在测试判据内
   (能量相对 1e-12,力 ≤ 1e-10·max(max|F|, 1));另报同一份计划连跑两次的差(共享模板用 atomicAdd,力的末位
   运行间可变;2026-12-16 第一版要求两次运行逐位相同,比这个噪声还紧,改掉)。N = 0 时只做数值、不计时。
5. 计时:同 12-08 kernel_bench:每份计划 launch() N 次后同步,交替 R 轮,取中位数(µs / 次区域求值,含宿主发射开销)。
   核对 auto 选的是否为实测更快的那个。
用法:python auto_bench.py OUT [N] [R]"""
import copy
import json
import os
import sys
import time

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests/md")
import numpy as np  # noqa: E402

from kernelcraft.analysis import cost  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import force_region  # noqa: E402
import test_torsion as T  # noqa: E402

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
R = int(sys.argv[3]) if len(sys.argv) > 3 else 6
os.makedirs(OUT, exist_ok=True)
lib = bt.load()
t0 = time.perf_counter()
consts = json.load(open(os.environ["CONSTS"])) if os.environ.get("CONSTS") else cost.calibrate(lib)
json.dump(consts, open(os.path.join(OUT, "consts.json"), "w"), indent=1)
print(f"calibrated in {time.perf_counter() - t0:.1f} s; tors points {consts['kernels']['tors']['points']}")
print(f"tsh points {consts['kernels']['tsh']['points']}")
for k in ("tors", "tsh"):
    print(k, "check:", [(c["param"], round(c["measured_us"], 2), round(c["predicted_us"], 2)) for c in consts["kernels"][k]["check"]])


def spec_for(M):
    if M == 0:
        return T._spec(T._ops_c2_like())
    spec0, _ = T._spec([])
    na = spec0["system"]["n_particles"]
    rng = np.random.default_rng(20261208)
    quads, seen = [], set()
    while len(quads) < M:
        q = tuple(int(v) for v in rng.choice(na, 4, replace=False))
        if min(q, q[::-1]) not in seen:
            seen.add(min(q, q[::-1]))
            quads.append(q)
    ops = []
    for k, q in enumerate(quads):
        ops += [T._tors(f"t{k}", q, at=0.3), T._tors(f"c{k}", q, "cos", k=50.0, at=0.2),
                T._tors(f"s{k}", q, "sin", k=50.0, at=-0.1)]
    return T._spec(ops)


rows = []
ok = True
for M in (0, 64, 512, 4096):
    spec, x = spec_for(M)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    regions = {"batch": force_region.export(copy.deepcopy(spec), torsion_cse=False, cost_consts=consts),
               "shared": force_region.export(copy.deepcopy(spec), torsion_cse=True, cost_consts=consts),
               "auto": force_region.export(copy.deepcopy(spec), torsion_cse="auto", cost_consts=consts)}
    (ch,) = regions["auto"]["explain"]["cse"]["choice"]
    picked = "shared" if ch["chosen"] == "kc_tpl_torsion_shared" else "batch"
    low = regions["auto"]["explain"]["cse"].get("lowered", {})
    same_plan = regions["auto"]["launches"] == regions[picked]["launches"]
    res = {t: force_region.run(lib, r, x, box) for t, r in regions.items()}
    eb, es = res["batch"][1], res["shared"][1]
    rel = abs(es - eb) / max(abs(eb), 1.0)
    dF = float(np.abs(res["shared"][0] - res["batch"][0]).max())
    fmax = max(float(np.abs(res[picked][0]).max()), 1.0)
    d_auto = (abs(res["auto"][1] - res[picked][1]) / max(abs(res[picked][1]), 1.0),
              float(np.abs(res["auto"][0] - res[picked][0]).max()))
    rep2 = force_region.run(lib, regions[picked], x, box)
    d_rep = (abs(rep2[1] - res[picked][1]) / max(abs(res[picked][1]), 1.0), float(np.abs(rep2[0] - res[picked][0]).max()))
    exact = d_auto[0] <= 1e-12 and d_auto[1] <= 1e-10 * fmax
    good = same_plan and exact and rel <= 1e-12 and dF <= 1e-10 * fmax
    ok &= good
    row = {"M": M, "requested": ch["requested"], "unique": ch["unique"], "warps": ch["warps"],
           "pred_us": ch["options_us"], "auto_chose": picked, "why": ch["why"], "lowered": low,
           "E_rel_shared_vs_batch": rel, "max_dF_shared_vs_batch": dF, "auto_plan_equals_choice": same_plan,
           "auto_vs_choice_E_rel_dF": d_auto, "repeat_same_plan_E_rel_dF": d_rep, "numbers_ok": bool(good)}
    if N == 0:
        rows.append(row)
        print(f"M {M:>5} ({ch['requested']}/{ch['unique']}): auto {picked}; shared vs batch E rel {rel:.2g} max|dF| {dF:.2g}; "
              f"auto vs choice plan equal {same_plan}, E rel {d_auto[0]:.2g} max|dF| {d_auto[1]:.2g}; repeat of the same plan "
              f"E rel {d_rep[0]:.2g} max|dF| {d_rep[1]:.2g}  {'PASS' if good else 'FAIL'}", flush=True)
        continue
    prs = {}
    for t in ("batch", "shared"):
        pr = force_region.Prepared(lib, regions[t])
        pr.set_inputs(x, box)
        prs[t] = pr
    for pr in prs.values():
        for _ in range(200):
            pr.launch()
    lib.call("kc_sync")
    meas = {t: [] for t in prs}
    for k in range(R):
        for t in (("shared", "batch") if k % 2 == 0 else ("batch", "shared")):
            lib.call("kc_sync")
            t1 = time.perf_counter()
            for _ in range(N):
                prs[t].launch()
            lib.call("kc_sync")
            meas[t].append((time.perf_counter() - t1) / N * 1e6)
    med = {t: float(np.median(v)) for t, v in meas.items()}
    faster = min(med, key=med.get)
    row.update(measured_median_us=med, measured_faster=faster, auto_matches_measured=picked == faster, runs_us=meas)
    rows.append(row)
    print(f"M {M:>5} ({ch['requested']}/{ch['unique']}): pred batch {ch['options_us']['kc_tpl_torsion_batch']:.2f} "
          f"shared {ch['options_us']['kc_tpl_torsion_shared']:.2f} -> auto {picked}; measured batch {med['batch']:.2f} "
          f"shared {med['shared']:.2f} -> faster {faster}; match {picked == faster}; E rel {rel:.2g} max|dF| {dF:.2g}; "
          f"auto==choice plan {same_plan}, numbers {'ok' if exact else 'DIFF'}", flush=True)
json.dump({"ok": bool(ok), "rows": rows}, open(os.path.join(OUT, "auto_bench.json"), "w"), indent=1)
print("auto_bench", "PASS" if ok else "FAIL", "(numbers; whether auto matches the faster measured template is reported, not gated)")
sys.exit(0 if ok else 1)
