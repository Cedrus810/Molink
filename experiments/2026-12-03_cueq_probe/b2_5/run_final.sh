#!/usr/bin/env bash
# B2-5 收尾(kasuga01 2080 Ti;冒烟,不可续跑):用最终构建
#  1. 重跑 OpenMM 端 + 参照(run_final/);2. 负对照(negative/);3. pair_mlp(/1 格式)经新模块的运行期回归(pair_regress/)。
set -euo pipefail
ROOT=/home/ruigengji/molink
EXP=$ROOT/experiments/2026-12-03_cueq_probe
D=$EXP/b2_5
M=$D/model
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CPY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
PJRT_CUEQ=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
PJRT_DEV=$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
LIB=$D/build/libmolink_jax_mlp.so
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$SHIM" "$ENV/bin/python" "$@"; }
mkdir -p "$D/run_final" "$D/negative" "$D/pair_regress"
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$D/run_final/run.txt"

MOLINK_PJRT_PLUGIN="$PJRT_CUEQ" MOLINK_JAX_PROBE_VERBOSE=1 omm "$EXP/cueq_gpu.py" "$M" "$LIB" "$D/run_final/gpu.npz" \
  > "$D/run_final/gpu.txt" 2> "$D/run_final/gpu.err"
MOLINK_PJRT_PLUGIN="$PJRT_CUEQ" omm "$EXP/cueq_gpu_negative.py" "$M" "$LIB" "$D/negative" "$D/negative/result.json" \
  > "$D/negative/run.txt" 2> "$D/negative/run.err" || true
P=$ROOT/experiments/2026-11-25_jaxmlp_base
MOLINK_PJRT_PLUGIN="$PJRT_DEV" omm "$P/pair_mlp_gpu.py" "$P/pair_cubic" "$LIB" "$D/pair_regress/gpu.npz" \
  > "$D/pair_regress/gpu.txt" 2> "$D/pair_regress/gpu.err"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT" "$ENV/bin/python" "$P/pair_mlp_ref.py" "$D/pair_regress/gpu.npz" "$P/pair_mlp.json" \
  > "$D/pair_regress/ref.txt" 2> "$D/pair_regress/ref.err"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT:$EXP" "$CPY" "$EXP/cueq_ref.py" "$D/run_final/gpu.npz" "$D/probe.json" "$D/run_final/result.json" "$D/spread/ommlibs.json" "$D/spread/piplibs.json" \
  > "$D/run_final/ref.txt" 2> "$D/run_final/ref.err"
tail -3 "$D/run_final/gpu.txt"; cat "$D/negative/run.txt"; tail -4 "$D/pair_regress/ref.txt"; cat "$D/run_final/ref.txt"
