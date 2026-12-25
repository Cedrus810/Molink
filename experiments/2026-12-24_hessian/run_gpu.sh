#!/bin/bash
# run_gpu.sh [cueq]:插件、edge_builder 20261223d,jax_mlp 20261224a。
# 缺省:openmm_dev,OpenMM 与插件在 GPU 上,jax 求导在 CPU 上(那里的 jax 用不了 GPU);cueq:openmm_dev_cueq,jax 也在 GPU 上
set -eo pipefail
export JAX_MLP_TAG=20261224a CUEQUIVARIANCE_OPS_U1D_ALGOS=4
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; cd $ROOT/experiments/2026-12-24_hessian
export PYTHONPATH="$ROOT/experiments/2026-12-22_reduction:$ROOT/experiments/2026-12-23_derivatives_batch:$PYTHONPATH" JAX_PLATFORMS=cpu OMP_NUM_THREADS=16
L=$HOME/scratch/molink_cue_links; [[ -d $L ]] && PYTHONPATH="$PYTHONPATH:$L"   # 181:只读软链接到 cueq 环境里的 cuequivariance、cuequivariance_jax、einops(MACE 适配器要用)
if [[ $1 == cueq ]]; then ENV=$HOME/miniforge3/envs/openmm_dev_cueq; export OPENMM_PLUGIN_DIR=$ENV/lib/plugins JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false; fi
LD_PRELOAD="$SHIM" exec "$ENV/bin/python" -u ${SCRIPT:-check.py}
