#!/bin/bash
# 构建 libmolink_jax_dpa4.so（abi.module 模块）。复用 sdk/examples/jax_probe 的 pjrt_util.h、PJRT 头文件与 jaxc。
# 用法: [CXX=…/x86_64-conda-linux-gnu-c++] build.sh <build_dir>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE="$HERE/../jax_probe"
OUT="${1:?build dir}"
mkdir -p "$OUT"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CXX="${CXX:-g++}"
INC=(-I "$PROBE" -I "$PROBE/third_party" -I "$HERE/../../include" -I "$ENV/targets/x86_64-linux/include")
"$CXX" -std=c++17 -O2 -g -Wall -Wno-missing-field-initializers -fPIC -shared "${INC[@]}" "$HERE/jax_dpa4_module.cpp" \
    -o "$OUT/libmolink_jax_dpa4.so" -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl
echo "built $OUT/libmolink_jax_dpa4.so"
