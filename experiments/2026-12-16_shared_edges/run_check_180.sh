#!/bin/bash
# 只跑 check.py(180;模型与模块已由 run_180.sh 编好)。冒烟。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-20261216T142058/cuda"
OUT="$HERE/check_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; md5sum "$HERE/check.py"; } > "$OUT/run.txt"
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" PYTHONDONTWRITEBYTECODE=1 \
  MOLINK_PJRT_PLUGIN=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so \
  OMP_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 CHECK_OUT="$OUT"
rc=0
LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" "$ENV/bin/python" "$HERE/check.py" "$B" \
  "$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" "$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so" "$HERE" \
  > "$OUT/check.txt" 2> "$OUT/check.err" || rc=$?
echo "check exit=$rc" >> "$OUT/check.txt"
echo "$OUT"
exit "$rc"
