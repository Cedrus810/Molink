#!/bin/bash
# run_gpu.sh <probes|mlmm|run>:180 / host-b
set -eo pipefail
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; cd ../2026-12-23_states
LD_PRELOAD="$SHIM" exec "$ENV/bin/python" "${SCRIPT:-main_check.py}" "$@"
