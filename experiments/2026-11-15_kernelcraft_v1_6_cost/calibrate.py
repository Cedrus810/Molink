"""V1-6 cost model 标定:在当前 GPU 上跑 microbench,常数表写 JSON(执行层工件)。
用法(仓库根目录):PYTHONPATH=compiler <python> experiments/2026-11-15_kernelcraft_v1_6_cost/calibrate.py <out.json>
"""
import json
import sys

from kernelcraft.analysis import cost
from kernelcraft.backends.cuda import binding_table as bt

lib = bt.load()
c = cost.calibrate(lib)
c["device_arch"] = lib.arch
open(sys.argv[1], "w").write(json.dumps(c, indent=2, ensure_ascii=False) + "\n")
print(f"n_sm {c['n_sm']}  t_launch {c['t_launch_us']:.2f} us  idle(1024 blocks) {c['idle_block']:+.2f} us")
for k, r in c["kernels"].items():
    pts = " ".join(f"{w}:{t:.1f}" for w, t in r["points"])
    chk = " ".join(f"w={x['w']} {x['measured_us']:.1f}/{x['predicted_us']:.1f}({100 * x['rel_err']:+.0f}%)" for x in r["check"])
    print(f"{k:10s} regs {r['regs']:3d} spill {r['local_bytes']} occ {r['blocks_per_sm']} | pts {pts} | check meas/pred {chk}")
