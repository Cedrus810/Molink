"""一次 `molink run`（jax_mlp，pair_mlp，CUDA mixed，报告间隔 50）。--no-check：把提交前检查换成空操作（= 2026-12-08 之前
的行为，只作对照）。用法：run_case.py <instance.json> <out> <total_steps> [--no-check]"""
import json
import os
import sys

from molink.cli import main

inst, out, total = sys.argv[1], sys.argv[2], sys.argv[3]
if "--no-check" in sys.argv:
    import molink.runtime.commit_checks as cc
    cc.run = lambda: None
rc = main(["run", "--manifest", "/home/ruigengji/molink/molink/forces/manifests/jax_mlp.yaml", "--instance", inst,
           "--driver", "driver:build", "--total-steps", total, "--out", out])
rows = [l.split(",")[0] for l in open(os.path.join(out, "energies.csv")).read().strip().splitlines()[1:]] \
    if os.path.exists(os.path.join(out, "energies.csv")) else []
st = json.load(open(os.path.join(out, "state.json")))["step"] if os.path.exists(os.path.join(out, "state.json")) else None
print(json.dumps({"out": os.path.basename(out), "rc": rc, "rows": rows, "state_step": st,
                  "checkpoints": sorted(f for f in os.listdir(out) if f.endswith(".chk"))}), flush=True)
