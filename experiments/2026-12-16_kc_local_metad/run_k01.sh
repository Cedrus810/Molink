#!/bin/bash
# kasuga01(2080 Ti)冒烟:kernelcraft_region 本地 MetaD。① check_metad:GPU 表 = 宿主网格;② molink run 连续 3000 步
# vs 1500 步 + 续跑到 3000 步,逐字节比较。openmm_dev 只读;环境同 experiments/2026-12-16_kc_molink_entry/run_k01.sh。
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
mkdir -p "$OUT/check"
"$ENV/bin/python" check_metad.py instance.json "$OUT/check" > "$OUT/check.log" 2>&1 || echo "check rc=$?" >> "$OUT/check.log"
M=$ROOT/molink/forces/manifests/kernelcraft_region.yaml
R=("$ENV/bin/python" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build)
"${R[@]}" --out "$OUT/run_a" --total-steps 3000 > "$OUT/run_a.log" 2>&1 || echo "run_a rc=$?" >> "$OUT/run_a.log"
"${R[@]}" --out "$OUT/run_b" --total-steps 1500 > "$OUT/run_b1.log" 2>&1 || echo "run_b1 rc=$?" >> "$OUT/run_b1.log"
"${R[@]}" --out "$OUT/run_b" --total-steps 3000 > "$OUT/run_b2.log" 2>&1 || echo "run_b2 rc=$?" >> "$OUT/run_b2.log"
"$ENV/bin/python" compare_resume.py "$OUT/run_a" "$OUT/run_b" > "$OUT/compare.log" 2>&1 || echo "compare rc=$?" >> "$OUT/compare.log"
echo "$OUT"
