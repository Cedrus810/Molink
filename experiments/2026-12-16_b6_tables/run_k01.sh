#!/bin/bash
# kasuga01 冒烟:B6 分段表更新验收(PLAN P1.2)。MOLINKForce 用 B6 构建 b6-20261127T102558(有 setTableValuesRange)。
# ① check_b6:同步 / 异步各 5 次更新,更新后下一次力评估生效;② molink run 1000 步(report 50 / update 100 / save 250):
#   range vs full、连续 vs 400 + 续跑、同步 vs 异步,energies / events / 最终表逐字节比较。openmm_dev 只读。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/b6-20261127T102558"
OUT="$HERE/k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT:$HERE"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" JAX_PLATFORMS=cpu
MOD=$ROOT/build/kc_module-abi15/libkernelcraft_module.so
PY="$ENV/bin/python"
cd "$HERE"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
"$PY" make_inputs.py "$MOD" > "$OUT/make_inputs.log" 2>&1
"$PY" check_b6.py "$OUT" > "$OUT/check_b6.log" 2>&1 || echo "rc=$?" >> "$OUT/check_b6.log"
R=("$PY" -m molink.cli run --manifest b6.yaml --driver driver_b6:build)
for asy in sync async; do
  for mode in range full; do
    "${R[@]}" --instance instance_${mode}_${asy}.json --out "$OUT/${mode}_${asy}" --total-steps 1000 > "$OUT/${mode}_${asy}.log" 2>&1 || echo "rc=$?" >> "$OUT/${mode}_${asy}.log"
  done
  "${R[@]}" --instance instance_range_${asy}.json --out "$OUT/split_${asy}" --total-steps 400 > "$OUT/split_${asy}_1.log" 2>&1 || echo "rc=$?" >> "$OUT/split_${asy}_1.log"
  "${R[@]}" --instance instance_range_${asy}.json --out "$OUT/split_${asy}" --total-steps 1000 > "$OUT/split_${asy}_2.log" 2>&1 || echo "rc=$?" >> "$OUT/split_${asy}_2.log"
done
"$PY" compare.py "$OUT/range_sync" "$OUT/full_sync" "$OUT/split_sync" "$OUT/range_async" "$OUT/full_async" "$OUT/split_async" > "$OUT/compare.log" 2>&1 || echo "rc=$?" >> "$OUT/compare.log"
echo "$OUT"
