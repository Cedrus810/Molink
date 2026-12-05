#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CXX="${CXX:-g++}"

"$CXX" -std=c++17 -O2 -g -Wall -Wextra -Wno-missing-field-initializers \
  -I "$HERE" -I "$HERE/third_party" -I "$ENV/targets/x86_64-linux/include" \
  "$HERE/jaxc.cpp" -o "$HERE/jaxc_cueq" \
  -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl \
  -Wl,-rpath,"$ENV/lib"

echo "built $HERE/jaxc_cueq"
