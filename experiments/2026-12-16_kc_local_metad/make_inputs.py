"""实例 JSON(2026-12-16):一个 2D cv_table_bias(距离 0–7 ∈ [0.6, 1.9] nm × 角度 (2, 3, 4) ∈ [1.0, 3.1] rad,
25 × 25,非周期,表名 fes)+ 本地 well-tempered MetaD:每 100 步沉积,高 0.8 kJ/mol,σ = (0.05 nm, 0.1 rad),γ = 6,300 K。
用法:python make_inputs.py MODULE_SO"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
inst = {"base_dir": HERE, "module": sys.argv[1], "force_group": 1,
        "operators": [{"name": "fes", "type": "cv_table_bias",
                       "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "lo": 0.6, "hi": 1.9,
                                  "kind2": "angle", "atoms2": {"indices": [2, 3, 4]}, "lo2": 1.0, "hi2": 3.1,
                                  "periodic": 0, "nx": 25, "ny": 25, "table": "fes"}}],
        "metad": {"table": "fes", "pace": 100, "height": 0.8, "sigma": [0.05, 0.1], "bias_factor": 6,
                  "temperature": 300}}
json.dump(inst, open(os.path.join(HERE, "instance.json"), "w"), indent=1)
print("ok")
