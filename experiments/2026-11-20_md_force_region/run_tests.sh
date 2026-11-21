#!/bin/bash
# M-D 第一段第 1 步(docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §4;用户 2026-11-20 "可以"):在 fulda 上用 ABI 11 的库
# (build/kernelcraft-abi11,181 上编)跑 tests/md/test_force_region.py(新)与 KERNELCRAFT 全套测试(回归)。
# 正确性测试,不计时。不可续跑(短)。输出 runs/<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
PY=/home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python
OUT="$HERE/runs/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi11" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "lib=$KERNELCRAFT_LIB_DIR"; } > "$OUT/run.txt"
cd "$ROOT"
rc=0; "$PY" -m pytest -q -p no:cacheprovider compiler/kernelcraft/tests/md/test_force_region.py > "$OUT/test_force_region.txt" 2>&1 || rc=$?
echo "test exit=$rc" >> "$OUT/test_force_region.txt"
echo "[$(date -Is)] force_region done" >> "$OUT/run.txt"
rc=0; "$PY" -m pytest -q -p no:cacheprovider compiler/kernelcraft/tests > "$OUT/test_kernelcraft_all.txt" 2>&1 || rc=$?
echo "test exit=$rc" >> "$OUT/test_kernelcraft_all.txt"
echo "[$(date -Is)] all done" >> "$OUT/run.txt"
