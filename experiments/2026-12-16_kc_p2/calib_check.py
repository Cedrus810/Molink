"""P2.4(2026-12-16):在本机自动标定(calib_cache.load_or_calibrate,按设备身份逐字段比对缓存,缺新 kernel 就重标),
再用 cse="auto" 导出 test_cv_group 的混合算子,打印 cost model 的选择与两种预测;同时实测两份计划(分组 / 不分组)
在 KERNELCRAFT 里的每次求值 µs(Prepared 常驻,背靠背 R 次后同步,6 轮交替取中位数)。用法:python calib_check.py <out.json>"""
import copy
import json
import sys
import time

import numpy as np

sys.path[:0] = ["/home/ruigengji/molink/compiler", "/home/ruigengji/molink/compiler/kernelcraft/tests",
                "/home/ruigengji/molink/compiler/kernelcraft/tests/md"]
from kernelcraft.analysis import calib_cache  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import force_region as fr  # noqa: E402
from test_cv_group import _mixed_ops, _refs, _spec, _table_coeffs  # noqa: E402

lib = bt.load()
consts, info = calib_cache.load_or_calibrate(lib)
print("calibration:", info["action"], info.get("reason"), info["path"])
for nm in ("cvg", "cvb", "tors", "tsh"):
    k = consts["kernels"].get(nm)
    if k:
        print(f"  {nm}: points {k['points']}  check {[round(c['rel_err'], 3) for c in k['check']]}  local {k['local_bytes']}")
spec, x = _spec(_mixed_ops())
refs = _refs(x)
ra = fr.export(copy.deepcopy(spec), refs=refs, cse="auto", cost_consts=consts)

names = [d["op_name"] for d in ra["launches"]]
print("auto plan uses cv_group:", "kc_tpl_cv_group" in names)
from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
ir = build_step_ir(copy.deepcopy(spec))
fp = cost.select(ir, fusion.propose(ir, cvgroup=True, refs=refs), cost.Model(consts), torsion_share=True, refs=refs)
cvd = [d for d in fp["decisions"] if d["kind"] == "cvgroup"]
for d in cvd:
    print("decision:", d["chosen"], d["options_us"], d["why"])
box = np.asarray(spec["system"]["box"], dtype=np.float64)
c = _table_coeffs(spec["operators"][-1])
plans = {"unfused": fr.export(copy.deepcopy(spec), refs=refs), "cv_group": fr.export(copy.deepcopy(spec), refs=refs, cse=True)}
prep = {}
for k, r in plans.items():
    p = fr.Prepared(lib, r)
    p.set_table("T2", c)
    p.set_inputs(x, box)
    prep[k] = p
R = 200
meas = {k: [] for k in prep}
for _ in range(6):
    for k, p in prep.items():
        p.launch()
        lib.call("kc_sync")
        t0 = time.perf_counter()
        for _r in range(R):
            p.launch()
        lib.call("kc_sync")
        meas[k].append(1e6 * (time.perf_counter() - t0) / R)
for k, v in meas.items():
    print(f"measured {k}: median {np.median(v):.2f} µs/eval  ({' '.join(f'{x:.1f}' for x in v)})")
for p in prep.values():
    p.close()
json.dump({"calib": info, "decisions": cvd, "measured_us": meas, "auto_uses_cv_group": "kc_tpl_cv_group" in names},
          open(sys.argv[1], "w"), indent=1, default=str)
