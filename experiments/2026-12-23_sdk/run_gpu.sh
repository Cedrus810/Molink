#!/bin/bash
# run_gpu.sh:模板(CUDA、Reference)应全过;broken/* 每个都应被抓住。180 / host-b
set -eo pipefail
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-23_sdk; export PYTHONDONTWRITEBYTECODE=1; O=${OUT:-out}
ck() { LD_PRELOAD="$SHIM" "$ENV/bin/python" -m molink.cli sdk check "$@"; }
for p in CUDA Reference; do ck demo_bonds --platform $p > $O/demo_$p.txt 2>&1 && echo "demo $p: ok" || echo "demo $p: FAIL"; done
for k in broken/*; do n=$(basename $k); ck $k > $O/broken_$n.txt 2>&1 && rc=0 || rc=$?; f=$(grep -c "\[FAIL\]" $O/broken_$n.txt || true); [[ $rc == 1 && $f -gt 0 ]] && echo "broken $n: caught, $f checks failed" || echo "broken $n: NOT CAUGHT (rc $rc, $f failed)"; done
