#!/bin/bash
# P2 端到端冒烟(真 OpenMM,CUDA mixed):e2e.py。openmm_dev 只读使用;冒烟,不可续跑。
# 用法:run_e2e.sh <tag>(k01 = kasuga01 2080 Ti;fulda = 5090,用 180 的 openmm_dev 副本)
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
B="$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda"
if [[ $1 == fulda ]]; then ENV=/home/canna/miniforge3/envs/openmm_dev; else ENV=/home/ruigengji/miniforge3/envs/openmm_dev; fi
OUT="$H/$1_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi16
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" PYTHONPATH="$B/python:$ROOT"
export LD_PRELOAD="$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader;
  md5sum "$H/e2e.py" "$ROOT/build/kc_module-abi16/libkernelcraft_module.so"; } > "$OUT/run.txt"
"$ENV/bin/python" "$H/e2e.py" "$ROOT/build/kc_module-abi16/libkernelcraft_module.so" "$OUT" 2000 > "$OUT/e2e.log" 2>&1 \
  || echo "rc=$?" >> "$OUT/e2e.log"
echo "$OUT"
