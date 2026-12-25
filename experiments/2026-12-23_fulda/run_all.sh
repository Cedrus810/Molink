#!/bin/bash
# host-b(5090),插件 20261223a:今天三项新功能的验收 → TYK2 1 ns NVE → 全量 GPU 回归。逐个跑,汇总 out/summary.txt。
# out/others.txt:每 10 s 记一次不是本队列的 GPU 进程(有就说明那一段的计时不能用)。
set -o pipefail
R=${MOLINK_ROOT:-$HOME/molink}/experiments; H=$R/2026-12-23_fulda; O=$H/out; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9
export PLUGIN_TAG=20261223a PYTHONDONTWRITEBYTECODE=1 CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 后者必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
rm -f $O/summary.txt $O/done $O/others.txt; ME=$(ps -o sid= -p $$ | tr -d ' ')
( while [[ ! -e $O/done ]] && kill -0 $$ 2>/dev/null; do for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do s=$(ps -o sid= -p $p | tr -d ' '); [[ -z $s || $s == "$ME" ]] || echo "$(date -Is) $(ps -o pid=,user=,args= -p $p | cut -c1-200)" >> $O/others.txt; done; sleep 10; done ) &
one() { local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err; local rc=$?
  echo "$(date +%T) $n rc=$rc $(( $(date +%s) - t ))s PASS=$(cat $O/$n.txt $O/$n.err | grep -c '\[PASS\]') FAIL=$(cat $O/$n.txt $O/$n.err | grep -c '\[FAIL\]') | $(tail -n 1 $O/$n.txt | cut -c1-330)" >> $O/summary.txt; }
red() { ( cd $1; shift; source $R/2026-12-22_reduction/env.sh 20261222r 20261222r; cd "$1"; shift; LD_PRELOAD=$SHIM $ENV/bin/python "$@" ); }
nve() { ( source $R/2026-12-22_reduction/env.sh 20261222r 20261222r; LD_PRELOAD=$SHIM:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12 $ENV/bin/python $H/nve_long.py "$@" ); }
echo "$(date -Is) plugin $PLUGIN_TAG" >> $O/summary.txt
one fixes red $R $R/2026-12-23_reduction_fixes check.py
for k in probes mlmm run; do one states_$k bash $R/2026-12-23_states/run_gpu.sh $k; done
for k in probes jax mace; do one replace_$k red $R $R/2026-12-23_replace_module check.py $k; done
for a in "ml 2" "mm 2" "ml 1" "mm 1"; do one nve_${a/ /_}fs nve $a; done
OUT=$O one sdk bash $R/2026-12-23_sdk/run_gpu.sh
OUT=$O/regression bash $R/2026-12-22_regression/regress_fulda.sh; cat $O/regression/summary.txt >> $O/summary.txt
date -Is >> $O/summary.txt; touch $O/done
