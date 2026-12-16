#!/bin/bash
# kasuga01:① KERNELCRAFT 模块 create 核对 op 码;② jax_mlp 新库溢出检查作用域;③ pair_mlp 实例换新库后按 v4 重新准入。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
ROOT=/home/ruigengji/molink
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
( ENV=/home/ruigengji/miniforge3/envs/openmm_dev; B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
  export KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
    OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT" \
    LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
  "$ENV/bin/python" "$HERE/check_kc_op.py" "$OUT/kc_op" "$ROOT/build/kc_module-abi15/libkernelcraft_module.so" > "$OUT/kc_op.log" 2>&1 ) || echo "rc=$?" >> "$OUT/kc_op.log"
cd $ROOT/experiments/2026-12-07_h2_force_admission
( source env.sh && export PYTHONPATH="$PYTHONPATH:$(pwd)" && $PY "$HERE/check_jax_scope.py" > "$OUT/jax_scope.log" 2> "$OUT/jax_scope.err" ) || echo "rc=$?" >> "$OUT/jax_scope.log"
( source env.sh && export PYTHONPATH="$PYTHONPATH:$(pwd)" && $PY readmit.py instance.json $ROOT/molink/forces/manifests/jax_mlp.yaml > "$OUT/readmit_pair_newlib.log" 2> "$OUT/readmit_pair_newlib.err" ) || echo "rc=$?" >> "$OUT/readmit_pair_newlib.log"
echo "$OUT"
