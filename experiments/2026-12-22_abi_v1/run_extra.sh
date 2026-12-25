#!/bin/bash
# ① 现有 pair_mlp 准入在新求值器 + 新构建下(不登记);② 每步耗时,新旧构建交替各 3 次。用法:run_extra.sh <stamp> <tag>
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/env_180.sh" "$1" "$2"; PY="$ENV/bin/python"
LD_PRELOAD="$SHIM" "$PY" - 2>/dev/null <<'P'
import json
from molink.forces.admission import admit
i = json.load(open("${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-07_h2_force_admission/instance.json"))
import os; i["module"] = os.environ["JAX_LIB"]
r = admit("${MOLINK_ROOT:-$HOME/molink}/molink/forces/manifests/jax_mlp.yaml", i, register=False)
print("pair_mlp", r.verdict, r.measured.get("max_scaled_force_residual"), [f.check for f in r.findings if f.status == "fail"])
P
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
O="$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda"
for k in 1 2 3; do
  BENCH=new LD_PRELOAD="$SHIM" "$PY" "$H/bench_step.py" 2>/dev/null
  BENCH=old JAX_LIB="$OLD_JAX_LIB" EB_LIB="$OLD_EB_LIB" PYTHONPATH="$O/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$O/plugins" LD_PRELOAD="$SHIM" "$PY" "$H/bench_step.py" 2>/dev/null
done
