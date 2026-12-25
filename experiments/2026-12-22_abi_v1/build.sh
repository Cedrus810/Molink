#!/bin/bash
# ABI v1 构建(host-a,只用 CPU):插件 df-<stamp>、jax_mlp、edge_builder、kc_module、abi_v1_probe。都是新目录(加 -<tag>)。
# 用法:build.sh <tag>
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT=${MOLINK_ROOT:-$HOME/molink}; L="$H/build_logs"; T="${1:?tag}"
CXX=$HOME/miniforge3/envs/openmm_dev/bin/x86_64-conda-linux-gnu-c++
source "$ROOT/projects/openmm-kokkos/env.sh"
cm() {  # 源目录 构建目录 日志名
  { cmake -S "$1" -B "$2" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
      -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" && cmake --build "$2" --parallel 4; } > "$L/$3.log" 2>&1
}
pids=()
bash "$ROOT/experiments/2026-12-16_module_dataflow/run.sh" build > "$L/plugin_stamp.txt" 2> "$L/plugin.err" & pids+=($!)
CXX="$CXX" bash "$ROOT/sdk/modules/jax_mlp/build.sh" "$ROOT/build/jax_mlp-$T" > "$L/jax_mlp.log" 2>&1 & pids+=($!)
cm "$ROOT/sdk/modules/edge_builder" "$ROOT/build/edge_builder-$T" edge_builder & pids+=($!)
cm "$ROOT/sdk/examples/abi_v1_probe" "$ROOT/build/abi_v1_probe-$T" abi_v1_probe & pids+=($!)
cm "$ROOT/compiler/kernelcraft/molink_module" "$ROOT/build/kc_module-abi16-$T" kc_module & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "exit=$rc" > "$L/exit.txt"; exit "$rc"
