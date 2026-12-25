"""D4 / 验收 C4:组 CV 标定后,cv_group 的绝对预测 vs 实测。
用法:KERNELCRAFT_CALIB_DIR=<目录> python c4_check.py <out.json>。混合算子取自 test_cv_group(八种 CV、18 个偏置),
另加几组不同规模的组 CV;每组测分组 / 不分组两份计划(去掉 force_zero 与 energy_reduce 后背靠背发射,6 轮交替取中位数)。"""
import copy, json, sys, time
import numpy as np
R = "<repo>/compiler"
sys.path[:0] = [R, R + "/kernelcraft/tests", R + "/kernelcraft/tests/md"]
from kernelcraft.analysis import calib_cache, cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import cv_node_bench as nb, force_region as fr  # noqa: E402
from test_cv_group import _mixed_ops, _refs, _spec, _table_coeffs  # noqa: E402

lib = bt.load()
consts, info = calib_cache.load_or_calibrate(lib)
errs = [(p, k, w, c["x"], c["y"], c["predicted_us"][i] / max(c["measured_us"][i], 1e-9))
        for p, t in consts["cv_nodes"].items() if p != "library" for k, e in t["kinds"].items() for c in e["check"] for i, w in enumerate(("single", "group"))]
print("检验点 预测/实测:", " ".join(f"{p}:{k}({x},{y}){w[0]}={r:.2f}" for p, k, w, x, y, r in errs))
model = cost.Model(consts)
pos = np.random.default_rng(5).random((nb.N_ATOMS, 3)) * 4.0


def sized(pbc, items):
    ops, refs = [], {}
    for i, (kind, x, y) in enumerate(items):
        p, r = nb._node(kind, x, y, pos)
        for s in "ab":
            ops.append(nb._op(f"{kind}{i}{s}", **copy.deepcopy(p)))
            if r:
                refs[ops[-1]["name"]] = r
    return nb._spec(ops, pbc), pos, refs, {}


cases = {}
s, x = _spec(_mixed_ops())
cases["mixed18"] = (s, x, _refs(x), {"T2": _table_coeffs(s["operators"][-1])})
for pbc in (0, 1):
    cases[f"rmsd150_path120x24_pbc{pbc}"] = sized(pbc, [("rmsd", 150, 1), ("path", 120, 24)])
    cases[f"coord3000p6_com90_gyr300_pbc{pbc}"] = sized(pbc, [("coordination", 3000, 6), ("com_distance", 90, 1), ("gyration", 300, 1)])
out, ok = {}, True
for name, (spec, x, refs, tabs) in cases.items():
    pbc = bool(spec["system"]["pbc"])
    ir = build_step_ir(copy.deepcopy(spec))
    fp = cost.select(ir, fusion.propose(ir, cvgroup=True, refs=refs), model, torsion_share=True, refs=refs, pbc=pbc)
    d = next(d for d in fp["decisions"] if d["kind"] == "cvgroup")
    pred = {"cv_group": d["options_us"]["kc_tpl_cv_group"], "unfused": d["options_us"]["unfused"]}
    prep = {}
    for k, cse in (("cv_group", True), ("unfused", False)):
        r = fr.export(copy.deepcopy(spec), refs=refs, cse=cse)
        p = fr.Prepared(lib, dict(r, launches=[q for q in r["launches"] if q["op_name"] not in ("force_zero", "energy_reduce")]))
        for t, c in tabs.items():
            p.set_table(t, c)
        p.set_inputs(x, spec["system"]["box"] if pbc else None)
        prep[k] = p
    meas = {k: [] for k in prep}
    for _ in range(6):
        for k, p in prep.items():
            p.launch(); lib.call("kc_sync"); t0 = time.perf_counter()
            for _r in range(50):
                p.launch()
            lib.call("kc_sync")
            meas[k].append(1e6 * (time.perf_counter() - t0) / 50)
    for p in prep.values():
        p.close()
    med = {k: float(np.median(v)) for k, v in meas.items()}
    good = all(0.5 <= pred[k] / med[k] <= 2 for k in med)
    ok &= good
    out[name] = {"predicted_us": pred, "measured_us": med, "chosen": d["chosen"]}
    print(f"{name}: " + "  ".join(f"{k} 预测 {pred[k]:.1f} / 实测 {med[k]:.1f} µs = {pred[k] / med[k]:.2f}" for k in med), "| 选", d["chosen"], "PASS" if good else "FAIL")
json.dump({"info": info, "cases": out, "checks": errs}, open(sys.argv[1], "w"), indent=1, default=str)
print("C4", "PASS" if ok else "FAIL")
