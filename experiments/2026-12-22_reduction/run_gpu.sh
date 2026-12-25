#!/bin/bash
# run_gpu.sh <插件 tag> <edge_builder tag> <脚本> [参数]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "$1" "$2"; shift 2; LD_PRELOAD="$SHIM" exec "$ENV/bin/python" "$@"
