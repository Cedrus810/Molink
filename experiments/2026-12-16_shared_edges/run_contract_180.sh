#!/bin/bash
# P3.6–P3.10 契约与 module_graph 入口(180;冒烟,不可续跑)。插件 build/df-20261216T152533(带契约比对)。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-20261216T152533"
OUT="$HERE/contract_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; md5sum "$HERE/contract_check.py" "$ROOT/molink/forces/entries/module_graph.py"; } > "$OUT/run.txt"
export PYTHONPATH="$B/cuda/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 JAX_PLATFORMS=cpu \
  MOLINK_PJRT_PLUGIN=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
rc=0
LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" "$ENV/bin/python" "$HERE/contract_check.py" \
  "$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" "$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so" "$HERE" \
  "$B/dataflow_probe/libmolink_dataflow_probe_cuda.so" \
  "$ROOT/projects/openmm-kokkos/build/df-20261216T142058/dataflow_probe/libmolink_dataflow_probe_cuda.so" \
  > "$OUT/contract_check.txt" 2> "$OUT/contract_check.err" || rc=$?
echo "contract_check exit=$rc" >> "$OUT/contract_check.txt"
echo "$OUT"
exit "$rc"
