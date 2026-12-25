#!/bin/bash
# nve.sh run <输出目录> <起点号> <ps> | show <输出目录>(181 / 183 / 180;3090 节点用 job_yayoi29.zsh)
set -eo pipefail
export JAX_MLP_TAG=20261224a H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-24_mts_run
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; export PYTHONPATH="$H:$PYTHONPATH"; cd $H
export MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so   # 与 compile.sh 同一个
LD_PRELOAD=$SHIM exec $ENV/bin/python nve.py "$@"
