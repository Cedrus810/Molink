#!/bin/bash
# 2026-12-22 构建(host-a,只用 CPU):插件 df-<stamp>(沿用 2026-12-16_module_dataflow/run.sh build)、jax_mlp、edge_builder。都是新目录。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT=${MOLINK_ROOT:-$HOME/molink}; L="$H/build_logs"
CXX=$HOME/miniforge3/envs/openmm_dev/bin/x86_64-conda-linux-gnu-c++
bash "$ROOT/experiments/2026-12-16_module_dataflow/run.sh" build > "$L/plugin_stamp.txt" 2> "$L/plugin.err" & p1=$!
CXX="$CXX" bash "$ROOT/sdk/modules/jax_mlp/build.sh" "$ROOT/build/jax_mlp-20261222" > "$L/jax_mlp.log" 2>&1 & p2=$!
( source "$ROOT/projects/openmm-kokkos/env.sh"
  cmake -S "$ROOT/sdk/modules/edge_builder" -B "$ROOT/build/edge_builder-20261222" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc"
  cmake --build "$ROOT/build/edge_builder-20261222" --parallel 4 ) > "$L/edge_builder.log" 2>&1 & p3=$!
rc=0
for p in "$p1" "$p2" "$p3"; do wait "$p" || rc=1; done
echo "exit=$rc" > "$L/exit.txt"
exit "$rc"
