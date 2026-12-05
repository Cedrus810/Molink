#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CXX="${CXX:-g++}"

"$CXX" -std=c++17 -O2 -g -Wall -Wextra -Wno-missing-field-initializers -fPIC -shared \
  -I "$HERE" -I "$HERE/third_party" -I "$HERE/../../../sdk/include" \
  -I "$ENV/targets/x86_64-linux/include" \
  "$HERE/jax_probe_module.cpp" -o "$HERE/libmolink_jax_probe_cueq.so" \
  -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl

echo "built $HERE/libmolink_jax_probe_cueq.so"
