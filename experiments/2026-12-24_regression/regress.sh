#!/bin/bash
# 全量 GPU 回归(2080 Ti,用户 2026-12-24 同意在 181 跑):插件 / edge_builder 20261223d,jax_mlp 20261224a,KERNELCRAFT 20261222j(没变)。
# 项目同 ../2026-12-23_fulda/regress_afterwork.sh,分两路同时跑。每项一个输出,汇总 out/summary.txt,跑完有 out/done。
set -o pipefail
R=${MOLINK_ROOT:-$HOME/molink}/experiments; O=$R/2026-12-24_regression/out
export PLUGIN_TAG=20261223d JAX_MLP_TAG=20261224a EDGE_BUILDER_TAG=20261223d CUEQUIVARIANCE_OPS_U1D_ALGOS=4 PYTHONDONTWRITEBYTECODE=1
one() { local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err < /dev/null; local rc=$?
  echo "$n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-120)" >> $O/summary.txt; }
red() { bash $R/2026-12-22_reduction/run_gpu.sh $PLUGIN_TAG $EDGE_BUILDER_TAG "$@"; }
{ date -Is; hostname; echo "plugin $PLUGIN_TAG edge_builder $EDGE_BUILDER_TAG jax_mlp $JAX_MLP_TAG"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } >> $O/summary.txt
( one reduction red check.py
  for k in pair dpa4 mace; do one virial_$k red $R/2026-12-22_virial/check.py $k; done
  for k in pair heavy; do one committee_$k bash $R/2026-12-22_committee/run_gpu.sh $k; done ) &
( for k in static run; do one region_$k bash $R/2026-12-22_region/run_gpu.sh check.py $k; done
  one tyk2_static bash $R/2026-12-22_tyk2_mlmm/run.sh static
  one substrate red $R/2026-12-22_substrate/e2e.py
  one kernelcraft bash $R/2026-12-22_jacobi/run_kc.sh new -m pytest -q -p no:cacheprovider ${MOLINK_ROOT:-$HOME/molink}/compiler/kernelcraft/tests ) &
wait; date -Is >> $O/summary.txt; touch $O/done
