#!/bin/bash
# run_gpu.sh <replace|deriv|batch|run>。插件 20261223b,jax_mlp 20261223b,edge_builder 20261222r
set -eo pipefail
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223b 20261222r; H=$ROOT/experiments/2026-12-23_derivatives_batch; cd $H
export MOLINK_JAX_MLP_LIB=$ROOT/build/jax_mlp-20261223b/libmolink_jax_mlp.so PYTHONPATH="$H:$ROOT/experiments/2026-12-22_reduction:$PYTHONPATH" MOLINK_COMPOSE_CACHE_DIR=$H/out/cache
if [[ $1 == batch ]]; then  # jax 要用 GPU:openmm_dev 的 jax 0.10.2 与 CUDA 插件 0.11.1 不兼容
  ENV=$HOME/miniforge3/envs/openmm_dev_cueq; export OPENMM_PLUGIN_DIR=$ENV/lib/plugins JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false; fi
LD_PRELOAD="$SHIM" exec "$ENV/bin/python" check.py "$@"
