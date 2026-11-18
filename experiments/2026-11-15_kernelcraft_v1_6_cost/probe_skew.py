"""V1-6 负例探查(冒烟):一个大 contact CV + 15 个 8×8 小 contact,比较 B1 unfused 与"能合就合"(V1-3 策略)。
用法(仓库根目录):PYTHONPATH=compiler <python> experiments/2026-11-15_kernelcraft_v1_6_cost/probe_skew.py
"""
import sys

import numpy as np

sys.path.insert(0, "benchmarks/kernelcraft")
from run_c0c3 import spec_for, system  # noqa: E402

from kernelcraft.analysis import fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import executor  # noqa: E402


def skew_spec(n, box, big, nsmall=15):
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
    if big:
        spec["operators"].append(contact("cbig", 0, big, n - big, big))
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    return spec


def p50(lib, plan, steps=2000, warm=200):
    r = executor.run(lib, plan, warm + steps, record_every=warm + steps)
    return float(np.percentile(r["trace"]["step_wall_ms"][warm:], 50))


lib = bt.load()
n, box, x, v, m = system(4096)
p50(lib, executor.lower(build_step_ir(skew_spec(n, box, 0)), skew_spec(n, box, 0), m, x, v), 2000, 0)
for big in (0, 256, 512, 1024, 2048):
    spec = skew_spec(n, box, big)
    ir = build_step_ir(spec)
    u = executor.lower(ir, spec, m, x, v)
    f = executor.lower(ir, spec, m, x, v, fusion_plan=fusion.propose(ir))
    tu, tf = p50(lib, u), p50(lib, f)
    print(f"big={big:5d}  unfused {tu:.3f} ms  fuse-all {tf:.3f} ms  ratio {tu / tf:.2f}x", flush=True)
