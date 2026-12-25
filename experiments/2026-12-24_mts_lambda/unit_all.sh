#!/bin/bash
# unit_all.sh:180 上跑整套单元测试(CPU,本地盘的 openmm_dev 副本),一个文件一个进程,6 路并行
cd ${MOLINK_ROOT:-$HOME/molink}; export O=$PWD/experiments/2026-12-24_mts_lambda/out/unit OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu; mkdir -p $O; rm -f $O/*
ls tests/test_*.py tests/observer/test_*.py tests/runtime/test_*.py | xargs -P 6 -I{} bash -c 'n=$(echo {} | tr / _); $HOME/miniforge3/envs/openmm_dev/bin/python -m pytest -q -p no:cacheprovider {} > $O/$n.log 2>&1; echo "{} rc=$? $(tail -n 1 $O/$n.log)" >> $O/summary.txt'
echo "ALL DONE $(date +%T)" >> $O/summary.txt
