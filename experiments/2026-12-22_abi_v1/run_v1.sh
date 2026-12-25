#!/bin/bash
# v1_check.py(180;冒烟,不可续跑)。用法:run_v1.sh <插件 stamp> <tag>
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/env_180.sh" "$1" "$2"
OUT="$H/v1_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; echo "$B $T"; md5sum "$H/v1_check.py"; } > "$OUT/run.txt"
rc=0; LD_PRELOAD="$SHIM" "$ENV/bin/python" "$H/v1_check.py" "$OUT/v1.json" > "$OUT/v1.txt" 2> "$OUT/v1.err" || rc=$?
echo "exit=$rc" >> "$OUT/v1.txt"; echo "$OUT"; cat "$OUT/v1.txt"; [[ $rc == 0 ]] || tail -8 "$OUT/v1.err"; exit "$rc"
