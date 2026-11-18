"""V1-5 显存实测:每个 (配置, N, 分配方式) 单独一个进程(避免同进程分配器复用已预留的页),
记录分配前后 cudaMemGetInfo 的 free 差(驱动页粒度,2080 Ti 上为 2 MiB)与请求字节数。只跑 boot + 1 步。
用法(仓库根目录):PYTHONPATH=compiler <python> experiments/2026-11-15_kernelcraft_v1_5_memory/mem_measure.py <out.json>
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHILD = r'''
import json, sys
sys.path.insert(0, "benchmarks/kernelcraft")
from run_c0c3 import system, spec_for
from kernelcraft.analysis import fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import executor
cfg, nt, fuse, mem = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1"
lib = bt.load()
n, box, x, v, m = system(nt)
spec = spec_for(cfg, n, box)
ir = build_step_ir(spec)
plan = executor.lower(ir, spec, m, x, v, fusion_plan=fusion.propose(ir) if fuse else None)
r = executor.run(lib, plan, 1, memory_plan=mem)
print(json.dumps({"config": cfg, "n": n, "fused": fuse, "memory_plan": mem, **r["trace"]["memory"]}))
'''


def main(out):
    rows = []
    for nt in (10648, 110592):
        for cfg in ("C0", "K32"):
            for fuse in (False, True):
                for mem in (False, True):
                    p = subprocess.run([sys.executable, "-c", CHILD, cfg, str(nt), str(int(fuse)),
                                        str(int(mem))], cwd=ROOT, capture_output=True, text=True,
                                       check=True)
                    rows.append(json.loads(p.stdout.strip().splitlines()[-1]))
                    print(rows[-1], flush=True)
    Path(out).write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
