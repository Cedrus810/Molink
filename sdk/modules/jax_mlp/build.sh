#!/bin/bash
# 构建 libmolink_jax_mlp.so(通用 JAX MLP abi.module 模块;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1)。
# 复用 sdk/examples/jax_probe 的 pjrt_util.h、PJRT 头文件与 jaxc。只要 g++ 与 CUDA driver 头文件,不要 nvcc。
# 用法: [CXX=…/x86_64-conda-linux-gnu-c++] build.sh <build_dir>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE="$HERE/../../examples/jax_probe"
OUT="${1:?build dir}"
mkdir -p "$OUT"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CXX="${CXX:-g++}"
INC=(-I "$PROBE" -I "$PROBE/third_party" -I "$HERE/../../include" -I "$ENV/targets/x86_64-linux/include")
"$CXX" -std=c++17 -O2 -g -Wall -Wno-missing-field-initializers -fPIC -shared "${INC[@]}" "$HERE/jax_mlp_module.cpp" \
    -o "$OUT/libmolink_jax_mlp.so" -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl
echo "built $OUT/libmolink_jax_mlp.so"
