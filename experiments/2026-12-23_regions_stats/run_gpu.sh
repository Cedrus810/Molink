#!/bin/bash
# run_gpu.sh <构建 tag> <regions|stats|run|cells|reserve>。构建:scripts/build_all.sh <tag> plugin jax_mlp edge_builder buffer_stats;先跑 prepare.sh <tag>
set -eo pipefail
TAG=${1:?用法: run_gpu.sh <tag> <项>}; CASE=${2:?缺少要跑的项}; export JAX_MLP_TAG=${JAX_MLP_TAG:-$TAG}   # env.sh 会改掉 S、T、B、ENV、ROOT
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh $TAG $TAG; H=$ROOT/experiments/2026-12-23_regions_stats; cd $H
export MOLINK_BUFFER_STATS_LIB=$ROOT/build/buffer_stats-$TAG/libmolink_buffer_stats.so MOLINK_COMPOSE_CACHE_DIR=$H/out/cache PYTHONPATH="$H:$PYTHONPATH"
if [[ $CASE == cells || $CASE == reserve ]]; then   # jax 要用 GPU:openmm_dev 里的 jax 只能用 CPU
  ENV=$HOME/miniforge3/envs/openmm_dev_cueq; export OPENMM_PLUGIN_DIR=$ENV/lib/plugins JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设,见项目 CLAUDE.md
  exec "$ENV/bin/python" batch.py "$CASE"
fi
export JAX_PLATFORMS=cpu; LD_PRELOAD="$SHIM" exec "$ENV/bin/python" accept.py "$CASE"
