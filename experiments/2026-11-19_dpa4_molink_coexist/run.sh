#!/bin/bash
# coexist.py：shim 开 / 关各一次（181 或 183，2080 Ti，几分钟）。可重跑（覆盖 log）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
B="$ROOT/projects/openmm-kokkos/build/np-20261110T155946/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
export PYTHONPATH="/home/ruigengji/OpenMMML-DPA4C/build/python:$B/python"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins"
export MOLINK_JAX_DPA4_LIB="$ROOT/experiments/2026-11-19_dpa4_openmm/build/libmolink_jax_dpa4.so"
export MOLINK_PJRT_PLUGIN=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export MOLINK_JAX_PROBE_VERBOSE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1
PY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
for mode in shim noshim; do
  rc=0
  if [[ $mode == shim ]]; then
    LD_PRELOAD="$SHIM" timeout 900 "$PY" "$HERE/coexist.py" > "$HERE/$mode.log" 2>&1 || rc=$?
  else
    timeout 900 "$PY" "$HERE/coexist.py" > "$HERE/$mode.log" 2>&1 || rc=$?
  fi
  echo "exit=$rc" >> "$HERE/$mode.log"
  echo "$mode exit=$rc"
done
