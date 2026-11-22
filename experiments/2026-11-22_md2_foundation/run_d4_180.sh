#!/bin/bash
# D4 冒烟(180,2080 Ti):空区域标定 + kernel 标定 + K = 2/8/32 预测对实测。冒烟,不可续跑。输出 d4_<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/d4_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=/home/ruigengji/molink/build/kernelcraft-abi11
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
"${PY:-/home/canna/miniforge3/envs/openmm_dev/bin/python}" "$HERE/d4_smoke.py" "$OUT" > "$OUT/console.log" 2>&1
