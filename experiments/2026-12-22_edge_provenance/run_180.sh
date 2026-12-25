#!/bin/bash
# 共享边数据同源校验(180,2080 Ti;冒烟,不可续跑)。用法:run_180.sh old | new <插件 stamp>
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${MOLINK_ROOT:-$HOME/molink}
ENV=$HOME/miniforge3/envs/openmm_dev
MODE="${1:?old | new <stamp>}"
if [[ "$MODE" == old ]]; then STAMP=20261216T152533; J=jax_mlp-20261216df; EBD=edge_builder-20261216
else STAMP="${2:?stamp}"; J=jax_mlp-20261222; EBD=edge_builder-20261222; fi
B="$ROOT/projects/openmm-kokkos/build/df-$STAMP/cuda"
OUT="$H/${MODE}_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so \
  PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
  JAX_LIB="$ROOT/build/$J/libmolink_jax_mlp.so" EB_LIB="$ROOT/build/$EBD/libmolink_edge_builder.so"
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; echo "plugin=$B";
  md5sum "$H/provenance_check.py" "$JAX_LIB" "$EB_LIB"; } > "$OUT/run.txt"
rc=0
LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" "$ENV/bin/python" "$H/provenance_check.py" "$MODE" \
  "$OUT/check.json" > "$OUT/check.txt" 2> "$OUT/check.err" || rc=$?
echo "exit=$rc" >> "$OUT/check.txt"
echo "$OUT"; cat "$OUT/check.txt"; [[ $rc == 0 ]] || tail -5 "$OUT/check.err"
exit "$rc"
