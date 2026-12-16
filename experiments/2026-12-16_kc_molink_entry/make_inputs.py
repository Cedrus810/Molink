"""写端到端用的实例 JSON 与参考文件(2026-12-16):三项 KERNELCRAFT 算子,
  pull  cv_bias distance(0, 7) harmonic κ 500、at 1.5(at 绑全局参数 pull_at)
  rmsd  cv_rmsd_bias 全部 8 个粒子对一条直线参考(RMSD 0 处的谐振)κ 200、at 0
  tab   cv_table_bias angle(1, 2, 3)1D 非周期表,[1.5, 3.14],20 节点,初始系数 = 高斯坑(coeff_file)
用法:python make_inputs.py MODULE_SO"""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.runtime import table_spline as ts

ref = np.zeros((8, 3))
ref[:, 0] = np.linspace(0.0, 0.25 * 7, 8)
np.save("ref_line.npy", ref)
g = np.linspace(1.5, 3.14, 20)
np.save("angle_coeffs.npy", ts.coefficients(-3.0 * np.exp(-0.5 * ((g - 2.6) / 0.2) ** 2), [20], [1.5, 3.14], periodic=False))
inst = {"base_dir": "/home/ruigengji/molink/experiments/2026-12-16_kc_molink_entry", "module": sys.argv[1],
        "force_group": 1, "globals_map": {"pull.at": "pull_at"},
        "operators": [
            {"name": "pull", "type": "cv_bias",
             "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "func": "harmonic", "k": 500.0, "at": 1.5}},
            {"name": "rmsd", "type": "cv_rmsd_bias",
             "params": {"group": {"indices": list(range(8))}, "ref_file": "ref_line.npy", "k": 200.0, "at": 0.0}},
            {"name": "tab", "type": "cv_table_bias",
             "params": {"kind": "angle", "atoms": {"indices": [1, 2, 3]}, "lo": 1.5, "hi": 3.14, "periodic": 0,
                        "nx": 20, "table": "angle", "coeff_file": "angle_coeffs.npy"}}]}
json.dump(inst, open("instance.json", "w"), indent=1)
print("ok")
