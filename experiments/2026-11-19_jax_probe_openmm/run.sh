#!/bin/bash
# JAX_MLP_DESIGN.md §4.2 第 2 步：jax_probe 在真 OpenMM 里的验收，shim 开 / 关各一次（181，2080 Ti，几分钟）。
# 插件用现成构建 projects/openmm-kokkos/build/np-20261110T155946（不重建）。可重跑（覆盖 log）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
B="$ROOT/projects/openmm-kokkos/build/np-20261110T155946/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
export PYTHONPATH="$B/python"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins"
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export MOLINK_JAX_PROBE_LIB="$HERE/build/libmolink_jax_probe.so"
export MOLINK_PJRT_PLUGIN="$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
export MOLINK_JAX_PROBE_VERBOSE=1 OPENMM_PRIMARY_CTX_SHIM_VERBOSE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=1
T="$ROOT/sdk/examples/jax_probe/test_jax_probe_openmm.py"
for mode in shim noshim; do
  rc=0
  if [[ $mode == shim ]]; then
    LD_PRELOAD="$SHIM" timeout 900 "$ENV/bin/python" "$T" "$HERE/model_n64" "$HERE/model_n3000" > "$HERE/$mode.log" 2>&1 || rc=$?
  else
    timeout 900 "$ENV/bin/python" "$T" "$HERE/model_n64" "$HERE/model_n3000" > "$HERE/$mode.log" 2>&1 || rc=$?
  fi
  echo "exit=$rc" >> "$HERE/$mode.log"
  echo "$mode exit=$rc"
done
