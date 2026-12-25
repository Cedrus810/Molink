#!/bin/bash
# 180 上跑 KERNELCRAFT 脚本 / 测试:bash run_kc.sh python <args…>(标定缓存写到本目录 calib_dev,不动 build/kernelcraft-calib)
D=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_substrate/kc
export KERNELCRAFT_LIB_DIR=${MOLINK_ROOT:-$HOME/molink}/build/kernelcraft-20261222f KERNELCRAFT_CALIB_DIR=${KERNELCRAFT_CALIB_DIR:-$D/calib_dev} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONPATH=${MOLINK_ROOT:-$HOME/molink}/compiler
PY=$HOME/miniforge3/envs/openmm_dev/bin/python; [[ -x $PY ]] || PY=$HOME/miniforge3/envs/openmm_dev/bin/python
shift; cd "$D" && exec "$PY" "$@"
