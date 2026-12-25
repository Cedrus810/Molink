#!/bin/bash
# run_gpu.sh [ps,缺省 100]:180 / 181 / 183(2080 Ti),三条腿依次跑
set -eo pipefail
export JAX_MLP_TAG=20261224a W=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-25_mts_npt; source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; cd $W
for l in mm mlmm mts2; do LD_PRELOAD=$SHIM $ENV/bin/python -u npt.py $l ${1:-100}; done; echo ALL DONE
