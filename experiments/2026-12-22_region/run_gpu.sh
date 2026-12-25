#!/bin/bash
# run_gpu.sh <脚本> [参数]
set -eo pipefail
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; cd ../2026-12-22_region; export PYTHONPATH="$PWD:$PYTHONPATH"
LD_PRELOAD="$SHIM" exec "$ENV/bin/python" "$@"
