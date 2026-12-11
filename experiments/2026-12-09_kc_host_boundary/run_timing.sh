#!/bin/bash
# 正常路径开销:ABI 13 / ABI 14 模块各 3 个进程交替(kasuga01 2080 Ti;openmm_dev 只读;不可续跑)。环境同 run_k01.sh。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/timing_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi14
export OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
for k in 1 2 3; do
  for t in abi13 abi14; do
    "$ENV/bin/python" "$HERE/timing.py" --out "$OUT" --tag $t --module "$ROOT/build/kc_module-$t/libkernelcraft_module.so" \
      >> "$OUT/console.log" 2>&1
  done
done
{ date -Is; uptime; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } >> "$OUT/run.txt"
echo "$OUT"
