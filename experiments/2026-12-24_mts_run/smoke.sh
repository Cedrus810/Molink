#!/bin/bash
# smoke.sh:计数;`molink run` 停在非保存步再续跑;改频率要被拒绝;和不经 CLI 的脚本比总能量
set -eo pipefail
export JAX_MLP_TAG=20261224a H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-24_mts_run MF=${MOLINK_ROOT:-$HOME/molink}/molink/forces/manifests/compose.yaml
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; export PYTHONPATH="$H:$PYTHONPATH"; cd $H; O=out/smoke; mkdir -p $O
py() { LD_PRELOAD=$SHIM $ENV/bin/python "$@"; }
run() { py -m molink.cli run --manifest $MF --instance $1 --driver mts_run:driver --total-steps $2 --out $O/run; }
date; py mts_run.py count; py mts_run.py spec $O/e2.json 2; py mts_run.py spec $O/e3.json 3
run $O/e2.json 300; run $O/e2.json 600
run $O/e3.json 700 && echo "FAIL: 改了频率没有被拒绝" || echo "refused rc=$?"
cat $O/run/energies.csv; echo "-- script"; py mts_run.py script 2 600; date
