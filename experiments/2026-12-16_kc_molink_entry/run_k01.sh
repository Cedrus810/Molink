#!/bin/bash
# kasuga01(2080 Ti)端到端冒烟:kernelcraft_region 入口。① attach() 对 oracle;② molink run 1000 步再续跑到 2000 步。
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
"$ENV/bin/python" make_inputs.py "$MOD" > "$OUT/make_inputs.log" 2>&1
"$ENV/bin/python" check.py instance.json > "$OUT/check.log" 2>&1 || echo "check rc=$?" >> "$OUT/check.log"
M=$ROOT/molink/forces/manifests/kernelcraft_region.yaml
"$ENV/bin/python" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build --out "$OUT/run" \
  --total-steps 1000 > "$OUT/run1.log" 2>&1 || echo "run1 rc=$?" >> "$OUT/run1.log"
"$ENV/bin/python" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build --out "$OUT/run" \
  --total-steps 2000 --resume > "$OUT/run2.log" 2>&1 || echo "run2 rc=$?" >> "$OUT/run2.log"
echo "$OUT"
