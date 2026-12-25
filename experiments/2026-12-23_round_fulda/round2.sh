#!/bin/bash
# host-b:TYK2 多时间步的小测试 + 测速(别的验收在 181 上跑)
R=${MOLINK_ROOT:-$HOME/molink}/experiments; H=$R/2026-12-23_round_fulda; O=$H/new; mkdir -p $O
one() { local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err; local rc=$?
  echo "$n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-120)" >> $O/summary.txt; }
date -Is >> $O/summary.txt
one mts bash $R/2026-12-23_tyk2_fe/run.sh mts 4


date -Is >> $O/summary.txt; touch $H/done2
