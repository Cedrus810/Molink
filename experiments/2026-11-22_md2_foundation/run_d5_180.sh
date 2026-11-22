#!/bin/bash
# D5 冒烟(180,2080 Ti):decide 两种情形 + 模块 create 打印说明(新 / 旧模块)。冒烟,不可续跑。输出 d5_<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
OUT="$HERE/d5_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi11
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
CONSTS="$(ls -td "$HERE"/d4_*/ | head -n 1)consts.json"
"$ENV/bin/python" "$HERE/d5_smoke.py" "$OUT" "$CONSTS" > "$OUT/console.log" 2>&1
