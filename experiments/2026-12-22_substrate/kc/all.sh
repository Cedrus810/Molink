#!/bin/bash
# KERNELCRAFT 全量(后台,依次 3 份并行):all.sh
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_substrate/kc; T=${MOLINK_ROOT:-$HOME/molink}/compiler/kernelcraft/tests; cd "$H"
run() { n=$1; shift; nice -n 10 bash run_kc.sh python -m pytest -q -p no:cacheprovider "$@" > "$n.log" 2>&1; echo "$n rc=$? $(tail -1 "$n.log")"; }
run md "$T/md" & run rest "$T/frontend" "$T/fusion" "$T/ir" "$T/memory" "$T/verifier" & run kernels "$T/kernels" "$T/oracle" "$T/verification" & wait
