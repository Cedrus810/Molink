"""实例 JSON(2026-12-16,B6):两个 cv_table_bias,表 ang(角度 (1,2,3),[1.5, 3.14],20 节点)与 dist(距离 0–7,
[0.8, 2.0],30 节点)。用法:python make_inputs.py MODULE_SO;写 instance_<mode>_<sync|async>.json 四份。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.runtime import table_spline as ts

HERE = os.path.dirname(os.path.abspath(__file__))
g = np.linspace(1.5, 3.14, 20)
np.save(os.path.join(HERE, "ang0.npy"), ts.coefficients(-3.0 * np.exp(-0.5 * ((g - 2.6) / 0.2) ** 2), [20], [1.5, 3.14], periodic=False))
h = np.linspace(0.8, 2.0, 30)
np.save(os.path.join(HERE, "dist0.npy"), ts.coefficients(2.0 * np.cos(4 * h), [30], [0.8, 2.0], periodic=False))
for mode in ("range", "full"):
    for asy in (False, True):
        inst = {"base_dir": HERE, "module": sys.argv[1], "force_group": 1, "async_execution": asy,
                "plan_file": os.path.join(HERE, f"plan_{mode}_{int(asy)}.txt"), "b6": {"mode": mode},
                "operators": [
                    {"name": "a", "type": "cv_table_bias",
                     "params": {"kind": "angle", "atoms": {"indices": [1, 2, 3]}, "lo": 1.5, "hi": 3.14, "periodic": 0,
                                "nx": 20, "table": "ang", "coeff_file": "ang0.npy"}},
                    {"name": "d", "type": "cv_table_bias",
                     "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "lo": 0.8, "hi": 2.0, "periodic": 0,
                                "nx": 30, "table": "dist", "coeff_file": "dist0.npy"}}]}
        json.dump(inst, open(os.path.join(HERE, f"instance_{mode}_{'async' if asy else 'sync'}.json"), "w"), indent=1)
print("ok")
