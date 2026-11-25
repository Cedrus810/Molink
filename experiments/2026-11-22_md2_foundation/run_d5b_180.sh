#!/bin/bash
# D5 补全冒烟(180):decide 在 OpenMM Context 里实测三个候选。冒烟,不可续跑。输出 d5b_<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/d5b_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi11
export PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/d5b_smoke.py" "$OUT" "$HERE/d6_cache" "$ROOT/build/kc_module-d5/libkernelcraft_module.so" > "$OUT/console.log" 2>&1
