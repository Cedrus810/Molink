#!/bin/bash
# 用新构建(tag 20261222f)跑脚本,host-b / 180:run_gpu.sh <python 脚本> [参数...]
set -eo pipefail
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_substrate; source "$H/../2026-12-22_abi_v1/env_180.sh" 20261222f 20261222f; unset JAX_PLATFORMS
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]] || export MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export MOLINK_JAX_MLP_LIB="$JAX_LIB" MOLINK_EDGE_BUILDER_LIB="$EB_LIB" MOLINK_KC_MODULE="$ROOT/build/kc_module-20261222j/libkernelcraft_module.so"
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-20261222j" KERNELCRAFT_CALIB_DIR=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_jacobi/calib LD_PRELOAD="$SHIM"
cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_jacobi; exec "$ENV/bin/python" "$@"
