"""V1-6 cost model 验证:每个工作负载 × 四种计划(B1 / 全部三段融合 / 全部单 block 融合 / cost model 选择),
实测步长 p50 与预测的 CV + VV 链部分耗时比较(其余算子四种计划相同,比较"相对 B1 的增量")。
用法(仓库根目录):PYTHONPATH=compiler <python> experiments/2026-11-15_kernelcraft_v1_6_cost/validate.py <consts.json> <out.json> [--repeats R]
"""
import argparse
import copy
import json
import sys

import numpy as np

sys.path.insert(0, "benchmarks/kernelcraft")
from run_c0c3 import spec_for, system  # noqa: E402

from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import executor  # noqa: E402


def skew_spec(n, box, big, nsmall=15):  # nsmall=0:只有一个大 contact
    spec = spec_for("C0", n, box)
    spec["operators"] = [o for o in spec["operators"] if o["type"] == "harmonic_bond"]

    def contact(name, a0, na, b0, nb):
        return {"name": name, "type": "cv_contact_bias", "kind": "force_provider",
                "params": {"group_a": {"indices": list(range(a0, a0 + na))},
                           "group_b": {"indices": list(range(b0, b0 + nb))},
                           "r0": 0.5, "p": 6, "k": 1.0, "c0": 2.0},
                "inputs": [{"buffer": "positions", "epoch": "t"}],
                "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
    for c in range(nsmall):
        spec["operators"].append(contact(f"cs{c}", 16 * c, 8, 16 * c + 8, 8))
    spec["operators"].append(contact("cbig", 0, big, n - big, big))
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    return spec


def workloads():
    for cfg in ("K2", "K8", "K32"):
        n, box, x, v, m = system(1000)
        yield cfg + "_N1000", spec_for(cfg, n, box), x, v, m
    for big in (256, 512):
        n, box, x, v, m = system(4096)
        yield f"skew{big}_N4096", skew_spec(n, box, big), x, v, m
    n, box, x, v, m = system(4096)
    yield "big256_N4096", skew_spec(n, box, 256, nsmall=0), x, v, m


def all_block(fp):
    fp = copy.deepcopy(fp)
    for g in fp["accepted"]:
        if g["lowering"] == "kc_tpl_contact_batch":
            g["lowering"] = "kc_tpl_contact_block"
    return fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("consts")
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()
    lib = bt.load()
    model = cost.Model(json.load(open(a.consts)))
    rows = []
    for name, spec, x, v, m in workloads():
        ir = build_step_ir(spec)
        fp = fusion.propose(ir)
        plans = {"B1": None, "fuse_all_batch": fp, "fuse_all_block": all_block(fp),
                 "cost_model": cost.select(ir, fp, model)}
        pred = {k: cost.predict_plan(model, ir, p) for k, p in plans.items()}
        meas = {}
        for k, p in plans.items():
            plan = executor.lower(ir, spec, m, x, v, fusion_plan=p)
            steps, warm = (2000, 200) if pred[k] < 2000 else (100, 10)
            ps = []
            for _ in range(a.repeats):
                r = executor.run(lib, plan, warm + steps, record_every=warm + steps)
                ps.append(float(np.percentile(r["trace"]["step_wall_ms"][warm:], 50)) * 1000)
            meas[k] = float(np.median(ps))
        best = min(meas, key=meas.get)
        cm = plans["cost_model"]
        row = {"workload": name, "pred_us": pred, "meas_p50_us": meas,
               "pred_delta_vs_B1_us": {k: pred[k] - pred["B1"] for k in plans},
               "meas_delta_vs_B1_us": {k: meas[k] - meas["B1"] for k in plans},
               "measured_best": best,
               "cost_model_groups": [[g["lowering"], len(g["members"])] for g in cm["accepted"]],
               "decisions": cm["decisions"]}
        rows.append(row)
        print(name, " | ".join(f"{k} pred {pred[k]:.1f} meas {meas[k]:.1f}" for k in plans),
              "| best", best, "| cm", row["cost_model_groups"], flush=True)
    json.dump(rows, open(a.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
