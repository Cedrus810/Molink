#!/bin/bash
# 181(host-a,2080 Ti)上的全量 GPU 回归:插件 20261223c,edge_builder 20261222r,jax_mlp 20261223b,KERNELCRAFT 20261222j。
# 项目同 ../2026-12-22_regression/regress_fulda.sh,模型换成 sm_75;MACE 用 naive 版(cueq 版只有 5090 的)。
# TYK2 的 sm_75 模型以前没编过,第一次先在本机 GPU 上编。用时没有测过。
# 每项一个输出,汇总 out/regression_181/summary.txt,跑完有 out/regression_181/done。
set -o pipefail
R=${MOLINK_ROOT:-$HOME/molink}/experiments; O=$R/2026-12-23_fulda/out/regression_181; mkdir -p $O; rm -f $O/summary.txt $O/done
export PLUGIN_TAG=20261223c JAX_MLP_TAG=20261223b CUEQUIVARIANCE_OPS_U1D_ALGOS=4 PYTHONDONTWRITEBYTECODE=1
one() { # 名字 命令…
  local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err; local rc=$?
  echo "$n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-120)" >> $O/summary.txt; }
red() { bash $R/2026-12-22_reduction/run_gpu.sh $PLUGIN_TAG 20261222r "$@"; }
{ date -Is; hostname; echo "plugin $PLUGIN_TAG jax_mlp $JAX_MLP_TAG"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } >> $O/summary.txt
one reduction red check.py
one virial_pair red $R/2026-12-22_virial/check.py pair
one virial_dpa4 red $R/2026-12-22_virial/check.py dpa4
one virial_mace red $R/2026-12-22_virial/check.py mace
one committee_pair bash $R/2026-12-22_committee/run_gpu.sh pair
one committee_heavy bash $R/2026-12-22_committee/run_gpu.sh heavy
one region_static bash $R/2026-12-22_region/run_gpu.sh check.py static
one region_run bash $R/2026-12-22_region/run_gpu.sh check.py run
M=$R/2026-12-22_tyk2_mlmm/models; [[ -s $M/mace_reg_sm_75/model.pjrt && -s $M/mace_alone_sm_75/model.pjrt ]] || one tyk2_compile bash $R/2026-12-22_tyk2_mlmm/run.sh compile
one tyk2_static bash $R/2026-12-22_tyk2_mlmm/run.sh static
one substrate red $R/2026-12-22_substrate/e2e.py
one kernelcraft bash $R/2026-12-22_jacobi/run_kc.sh new -m pytest -q -p no:cacheprovider ${MOLINK_ROOT:-$HOME/molink}/compiler/kernelcraft/tests
date -Is >> $O/summary.txt; touch $O/done
