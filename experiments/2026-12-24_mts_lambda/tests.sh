#!/bin/bash
# tests.sh:180 上用本地盘的 openmm_dev 副本跑相关单元测试(CPU),一个文件一个进程
cd ${MOLINK_ROOT:-$HOME/molink}; O=experiments/2026-12-24_mts_lambda/out; export OMP_NUM_THREADS=2 OPENMM_CPU_THREADS=2 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
for t in "$@"; do ($HOME/miniforge3/envs/openmm_dev/bin/python -m pytest -q -p no:cacheprovider tests/$t.py > $O/${t}_180.log 2>&1; echo "$t rc=$?" >> $O/tests_180.txt) & done; wait; echo "$(date +%T) done" >> $O/tests_180.txt
