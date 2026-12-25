#!/bin/bash
# 每步耗时:新旧构建交替各 3 次(host-a / 180)。用法:run_bench.sh <stamp> <tag>
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/env_180.sh" "$1" "$2"; PY="$ENV/bin/python"
O="$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda"; hostname
for k in 1 2 3; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  BENCH=new LD_PRELOAD="$SHIM" "$PY" "$H/bench_step.py" 2>/dev/null
  BENCH=old JAX_LIB="$OLD_JAX_LIB" EB_LIB="$OLD_EB_LIB" PYTHONPATH="$O/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$O/plugins" LD_PRELOAD="$SHIM" "$PY" "$H/bench_step.py" 2>/dev/null
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
