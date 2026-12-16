#!/bin/bash
# 180:jaxc 编探针模型(sm_75),跑 probe_counts.py。冒烟。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
"$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc" "$PJRT" "$H/probe/model.mlir" "$H/probe/compile_options.pb" \
  "$H/probe/model.pjrt" > "$H/probe/jaxc.log" 2>&1
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
  PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1 MOLINK_JAX_MLP_COUNTS=1 MOLINK_JAX_PROBE_VERBOSE=1
LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" "$ENV/bin/python" "$H/probe_counts.py" \
  "$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" "$H/probe" > "$H/probe_counts.txt" 2> "$H/probe_counts.err"
