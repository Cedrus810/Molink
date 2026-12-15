#!/bin/bash
# 180 只重跑 check(环境同 run_smoke_180.sh)。openmm_dev 只读。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/check180_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi14
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/full_job.py" --mode check --out "$OUT" --module "$ROOT/build/kc_module-abi14/libkernelcraft_module.so" \
  --molink-build "$B/cuda" --calib-dir "$HERE/calib_cache" --steps "${STEPS:-200000}" > "$OUT/console.log" 2>&1
echo "rc=$?" > "$OUT/rc.txt"
