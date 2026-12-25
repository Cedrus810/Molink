#!/bin/bash
# 全部 GPU 验收在 5090 上用最新构建(插件 / edge_builder 20261222r,jax_mlp 20261222v,KERNELCRAFT 20261222j)依次重跑。每项一个输出,汇总在 out/summary.txt。
set -o pipefail
R=${MOLINK_ROOT:-$HOME/molink}/experiments; O=${OUT:-$R/2026-12-22_regression/out}; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9; rm -f $O/summary.txt $O/done
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
one() { # 名字 命令…
  local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err; local rc=$?
  echo "$n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-120)" >> $O/summary.txt; }
red() { bash $R/2026-12-22_reduction/run_gpu.sh 20261222r 20261222r "$@"; }
cue() { ( source $R/2026-12-22_reduction/env.sh 20261222r 20261222r; LD_PRELOAD=$SHIM:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12 $ENV/bin/python "$@" ); }
date -Is >> $O/summary.txt; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader >> $O/summary.txt
one reduction red check.py
one virial_pair red $R/2026-12-22_virial/check.py pair
one virial_dpa4 red $R/2026-12-22_virial/check.py dpa4
one virial_mace cue $R/2026-12-22_virial/check.py mace_cueq
one committee_pair bash $R/2026-12-22_committee/run_gpu.sh pair
one committee_heavy bash $R/2026-12-22_committee/run_gpu.sh heavy
one region_static bash $R/2026-12-22_region/run_gpu.sh check.py static
one region_run bash $R/2026-12-22_region/run_gpu.sh check.py run
one tyk2_static bash $R/2026-12-22_tyk2_mlmm/run.sh static
one substrate red $R/2026-12-22_substrate/e2e.py
one kernelcraft bash $R/2026-12-22_jacobi/run_kc.sh new -m pytest -q -p no:cacheprovider ${MOLINK_ROOT:-$HOME/molink}/compiler/kernelcraft/tests
date -Is >> $O/summary.txt; touch $O/done
