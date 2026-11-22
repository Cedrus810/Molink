"""D4 冒烟(docs/PLAN_2026-11-22_MD2_FOUNDATION.md §2 D4):在当前 GPU 上
1. calibrate_region:空力区域(force_zero + energy_reduce)在 5 个 N 上的 µs/次;
2. cost.calibrate:kernel 常数表(V1-6 的 microbench);
3. N = 23558(DHFR 尺寸,随机坐标)、K = 2 / 8 / 32(K/2 distance + K/2 个 3×3 contact)的力区域:
   同一物理量(kc_exec_forces 背靠背发射的 µs/次)的预测(predict_region + region_fixed)与实测,融合 / 不融合各一。
不含 abi.module 的 gather / scatter 与转换(在模块里)。冒烟,不可续跑。用法:python d4_smoke.py <outdir>
"""
import copy
import json
import os
import sys
import time

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests")

from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import force_region, region_bench  # noqa: E402
from fusion.test_backend_choice import _spec  # noqa: E402


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    lib = bt.load()
    t0 = time.time()
    region = region_bench.calibrate_region(lib)
    t_region = time.time() - t0
    t0 = time.time()
    consts = cost.calibrate(lib)
    t_cal = time.time() - t0
    consts["region"] = region
    json.dump(consts, open(os.path.join(out, "consts.json"), "w"), indent=1)
    print(f"calibrate_region {t_region:.1f} s: {region['points']}")
    print(f"calibrate {t_cal:.1f} s: n_sm {consts['n_sm']} t_launch {consts['t_launch_us']:.2f} µs")
    model = cost.Model(consts)
    rows = []
    for k in (2, 8, 32):
        spec = _spec(k)
        ir = build_step_ir(copy.deepcopy(spec))
        sel = cost.select(ir, fusion.propose(ir), model)
        fixed = cost.region_fixed(consts, spec["system"]["n_particles"])
        for tag, fp, cc in (("unfused", None, None), ("fused", sel, consts)):
            r = force_region.export(copy.deepcopy(spec), fuse=fp is not None, cost_consts=cc)
            meas = region_bench.time_region(lib, r)
            pred = cost.predict_region(model, ir, fp) + fixed
            rows.append({"K": k, "plan": tag, "launches": len(r["launches"]),
                         "kernels": r["explain"]["kernels_per_region"], "predicted_us": pred,
                         "measured_us": meas["median_us"], "rounds_us": meas["rounds_us"],
                         "rel_err": (pred - meas["median_us"]) / meas["median_us"]})
            print(f"K={k:2d} {tag:7s} launches {len(r['launches']):2d} kernels {rows[-1]['kernels']:2d} "
                  f"predicted {pred:7.2f} µs measured {meas['median_us']:7.2f} µs "
                  f"(rounds {min(meas['rounds_us']):.2f}–{max(meas['rounds_us']):.2f}) rel_err {rows[-1]['rel_err']:+.1%}")
    json.dump({"rows": rows, "t_calibrate_region_s": t_region, "t_calibrate_s": t_cal},
              open(os.path.join(out, "d4_smoke.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
