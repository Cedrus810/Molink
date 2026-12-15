#!/bin/bash
# kasuga01(2080 Ti)冒烟:ABI 15 gyration(经 kernelcraft_region 入口)vs 原生 CustomCVForce。openmm_dev 只读,不可续跑。
# 环境照 experiments/2026-12-09_kc_host_boundary/run_k01.sh。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/gyr_k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT" JAX_PLATFORMS=cpu
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/module_check_gyr.py" --out "$OUT" --module "$ROOT/build/kc_module-abi15/libkernelcraft_module.so" \
  --molink-build "$B/cuda" > "$OUT/console.log" 2>&1 || echo "rc=$?" >> "$OUT/console.log"
echo "$OUT"
