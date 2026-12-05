#!/bin/bash
# 构建 jax_probe：jaxc（构建期工具）+ libmolink_jax_probe.so（abi.module 模块）。只要 g++ 与 CUDA driver 头文件，不要 nvcc。
# 用法: build.sh <build_dir>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?build dir}"
mkdir -p "$OUT"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CXX="${CXX:-g++}"   # fulda 等机器用 conda 编译器: CXX=$ENV/bin/x86_64-conda-linux-gnu-c++
INC=(-I "$HERE" -I "$HERE/third_party" -I "$HERE/../../include" -I "$ENV/targets/x86_64-linux/include")
"$CXX" -std=c++17 -O2 -g -Wall -Wno-missing-field-initializers "${INC[@]}" "$HERE/jaxc.cpp" -o "$OUT/jaxc" -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl -Wl,-rpath,"$ENV/lib"
"$CXX" -std=c++17 -O2 -g -Wall -Wno-missing-field-initializers -fPIC -shared "${INC[@]}" "$HERE/jax_probe_module.cpp" \
    -o "$OUT/libmolink_jax_probe.so" -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl
echo "built $OUT/jaxc $OUT/libmolink_jax_probe.so"
