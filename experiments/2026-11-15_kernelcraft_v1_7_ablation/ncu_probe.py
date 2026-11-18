"""V1-7:给 ncu 采集用的短运行(boot + nsteps 步)。用法:PYTHONPATH=compiler <python> ncu_probe.py <配置> <N> <B1|B3> [nsteps]"""
import sys

sys.path.insert(0, "benchmarks/kernelcraft")
import json  # noqa: E402

from run_c0c3 import spec_for, system  # noqa: E402

from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import executor  # noqa: E402

cfg, nt, var = sys.argv[1], int(sys.argv[2]), sys.argv[3]
nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
consts = sys.argv[5] if len(sys.argv) > 5 else None
lib = bt.load()
n, box, x, v, m = system(nt)
spec = spec_for(cfg, n, box)
ir = build_step_ir(spec)
fp = None
if var != "B1":
    fp = cost.select(ir, fusion.propose(ir), cost.Model(json.load(open(consts))))
executor.run(lib, executor.lower(ir, spec, m, x, v, fusion_plan=fp), nsteps)
