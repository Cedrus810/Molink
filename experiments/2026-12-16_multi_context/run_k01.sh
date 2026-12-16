#!/bin/bash
# kasuga01 冒烟:两个 Context 同进程隔离(P1.1)。
# openmm_dev 只读,不可续跑(冒烟)。环境照 experiments/2026-12-15_kc_table_bias/run_k01.sh,另设 PYTHONPATH /
# OPENMM_KOKKOS_PLUGIN_DIR(molinkforce 与插件,同 molink.jaxmlp.force 的约定)。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT:$HERE"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" JAX_PLATFORMS=cpu
MOD=$ROOT/build/kc_module-abi15/libkernelcraft_module.so
cd "$HERE"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
M=$ROOT/molink/forces/manifests/kernelcraft_region.yaml
"$ENV/bin/python" two_contexts.py "$OUT" "${MOD_OVERRIDE:-$MOD}" > "$OUT/console.log" 2>&1 || echo "rc=$?" >> "$OUT/console.log"
echo "$OUT"
