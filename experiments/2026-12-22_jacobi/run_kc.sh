#!/bin/bash
# run_kc.sh <old|new> <python 参数...>:old = build/kernelcraft-20261222f,new = build/kernelcraft-20261222j(Jacobi 置零)
D=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_jacobi; T=$([[ $1 == old ]] && echo 20261222f || echo 20261222j); shift
export KERNELCRAFT_LIB_DIR=${MOLINK_ROOT:-$HOME/molink}/build/kernelcraft-$T KERNELCRAFT_CALIB_DIR=$D/calib PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONPATH=${MOLINK_ROOT:-$HOME/molink}/compiler
PY=$HOME/miniforge3/envs/openmm_dev/bin/python; [[ -x $PY ]] || PY=$HOME/miniforge3/envs/openmm_dev/bin/python
cd "$D" && exec "$PY" "$@"
