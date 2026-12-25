#!/bin/bash
# D5 冒烟(host-b 5090;不可续跑):run_fulda.sh <插件 stamp> <tag> <parity|big|dpa4|run>。Python 用 $HOME 的 openmm_dev 副本(只读)。
set -eo pipefail
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_compose/d5; source "$H/../../2026-12-22_abi_v1/env_180.sh" "$1" "$2"; PY="$ENV/bin/python"; unset JAX_PLATFORMS
export MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export MOLINK_JAX_MLP_LIB="$JAX_LIB" MOLINK_EDGE_BUILDER_LIB="$EB_LIB" MOLINK_KC_MODULE="$ROOT/build/kc_module-abi16-20261222v1/libkernelcraft_module.so"
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi16" KERNELCRAFT_CALIB_DIR="$H/out/calib"
mkdir -p "$H/out"; cd "$H"; export PYTHONPATH="$H:$PYTHONPATH" LD_PRELOAD="$SHIM"
case "$3" in
  parity) exec "$PY" contract_parity.py;;
  big) exec "$PY" auto_check.py big 300 "$H/out/auto_big.json";;
  dpa4) exec "$PY" auto_check.py dpa4 60 "$H/out/auto_dpa4.json";;
  run) exec "$PY" run_check.py;;
esac
