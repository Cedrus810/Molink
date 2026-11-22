#!/bin/bash
# KERNELCRAFT 测试(180,2080 Ti;180 本地 openmm_dev 副本只读使用;ABI 11 库 build/kernelcraft-abi11)。
# 用法:./run_tests_180.sh <tag>  输出 tests_<tag>.txt。D1 改动前后各跑一次对照。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
TAG="$1"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi11"
cd "$ROOT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$HERE/tests_$TAG.txt"
rc=0; /home/canna/miniforge3/envs/openmm_dev/bin/python -m pytest -q -p no:cacheprovider compiler/kernelcraft/tests >> "$HERE/tests_$TAG.txt" 2>&1 || rc=$?
echo "exit=$rc $(date -Is)" >> "$HERE/tests_$TAG.txt"
