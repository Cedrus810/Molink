#!/bin/bash
# run_gpu.sh <pair|heavy>:180 / host-b。heavy 在 5090 上用 MACE 的 cueq 版。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; cd "$HERE"; export PYTHONPATH="$HERE:$PYTHONPATH"
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9; [[ $1 == heavy && -d $L ]] && SHIM=$SHIM:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12
LD_PRELOAD="$SHIM" exec "$ENV/bin/python" e2e.py "$1"
