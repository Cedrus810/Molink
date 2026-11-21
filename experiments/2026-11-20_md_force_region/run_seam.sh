#!/bin/bash
# M-D 第一段第 2 步冒烟(fulda;docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §4):openmm_seam.py,DHFR + 8 distance + 8 contact。
# 插件:build/mb-20261120T163052(M-B);模块:build/kc_module-dev/libkernelcraft_module.so(181 上编,openmm_dev nvcc)。
# 正确性,不计时。不可续跑(短)。输出 runs_seam/<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
set +u; source "$ROOT/projects/openmm-kokkos/env.sh"; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
OUT="$HERE/runs_seam/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
python "$HERE/openmm_seam.py" --out "$OUT" --nd "${ND:-8}" --nc "${NC:-8}" \
    --module "$ROOT/build/kc_module-dev/libkernelcraft_module.so" > "$OUT/console.log" 2>&1
