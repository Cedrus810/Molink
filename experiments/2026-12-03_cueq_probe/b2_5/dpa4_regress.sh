#!/usr/bin/env bash
# B2-5 回归(kasuga01 2080 Ti;冒烟):改过的 jax_mlp 模块原样跑 jaxmlp_base 的 DPA4 压实检查(compact_check.py,/1 格式)。
set -euo pipefail
ROOT=/home/ruigengji/molink
D=$ROOT/experiments/2026-12-03_cueq_probe/b2_5
P=$ROOT/experiments/2026-11-25_jaxmlp_base
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
OUT=$D/dpa4_regress; mkdir -p "$OUT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$P/compact_check.py" "$P" "$D/build/libmolink_jax_mlp.so" > "$OUT/check.txt" 2> "$OUT/check.err"
tail -12 "$OUT/check.txt"
