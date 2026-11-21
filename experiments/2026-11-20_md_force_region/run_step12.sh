#!/bin/bash
# 第 1 步判据改正后重跑 test_force_region.py,接着第 2 步 OpenMM 对照冒烟(run_seam.sh)。fulda;正确性,不计时。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
OUT="$HERE/runs/$(date +%Y%m%dT%H%M%S)_rerun"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi11" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
rc=0; /home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python -m pytest -q -p no:cacheprovider \
    compiler/kernelcraft/tests/md/test_force_region.py > "$OUT/test_force_region.txt" 2>&1 || rc=$?
echo "test exit=$rc" >> "$OUT/test_force_region.txt"
rc=0; "$HERE/run_seam.sh" || rc=$?
echo "seam exit=$rc" >> "$OUT/test_force_region.txt"
