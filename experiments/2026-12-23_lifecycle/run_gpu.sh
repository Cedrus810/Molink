#!/bin/bash
# run_gpu.sh <state|identity|run|batch|mixed>。插件 20261223c,jax_mlp 20261223b,edge_builder 20261222r
set -eo pipefail
export JAX_MLP_TAG=${JAX_MLP_TAG:-20261223b}
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223c 20261222r; H=$ROOT/experiments/2026-12-23_lifecycle; cd $H
export PYTHONPATH="$ROOT/experiments/2026-12-22_reduction:$PYTHONPATH" MOLINK_COMPOSE_CACHE_DIR=$H/out/cache
if [[ $1 == batch || $1 == mixed ]]; then ENV=$HOME/miniforge3/envs/openmm_dev_cueq; export OPENMM_PLUGIN_DIR=$ENV/lib/plugins JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false; fi
export LD_PRELOAD="$SHIM"; if [[ $1 == mixed ]]; then exec "$ENV/bin/python" mixed.py; fi; exec "$ENV/bin/python" check.py "$@"
