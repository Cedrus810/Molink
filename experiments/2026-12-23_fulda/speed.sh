#!/bin/bash
# host-b(5090)只测速:插件 20261223a 各项两遍;轻的几项另用 20261222r 对照(交错跑)。结果 out/speed.txt,别人的 GPU 进程记 out/speed_others.txt。
set -o pipefail
R=${MOLINK_ROOT:-$HOME/molink}/experiments; O=$R/2026-12-23_fulda/out; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9; SPEED=$O/speed.txt
export PYTHONDONTWRITEBYTECODE=1 CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 后者必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
rm -f $SPEED $O/speed_others.txt $O/speed_done; ME=$$
( while [[ ! -e $O/speed_done ]] && kill -0 $ME 2>/dev/null; do for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [[ $(ps -o sid= -p $p | tr -d ' ') == $(ps -o sid= -p $ME | tr -d ' ') ]] || echo "$(date -Is) $(ps -o pid=,user=,args= -p $p | cut -c1-200)" >> $O/speed_others.txt; done; sleep 3; done ) &
go() { # 插件 目录 脚本 参数…
  local tag=$1 d=$2; shift 2
  ( export PLUGIN_TAG=$tag; source $R/2026-12-22_reduction/env.sh $tag 20261222r; cd $R/$d; export PYTHONPATH="$PWD:$PYTHONPATH"
    LD_PRELOAD=$SHIM:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12 $ENV/bin/python "$@" 2>> $O/speed.err | grep -E "step|observe" | sed "s/^/$(date +%T) $tag ${d#2026-12-22_} | /" >> $SPEED ) || echo "$(date +%T) $tag $d $* FAILED" >> $SPEED; }
N=20261223a; P=20261222r
for r in 1 2; do
  for t in $P $N; do go $t 2026-12-22_tyk2_mlmm check.py speed mm 2; go $t 2026-12-22_tyk2_mlmm check.py speed mace_regcueq 2; go $t 2026-12-22_reduction timing.py plain; done
  for m in "mm 1" "mace_regcueq 1" "mace_reg 1" "mace_reg 2"; do go $N 2026-12-22_tyk2_mlmm check.py speed $m; done
  for m in mm mace_regcueq_sm_120 mace_reg_sm_120; do go $N 2026-12-22_region speed.py $m; done
  for m in dpa4 mace both both_conc; do go $N 2026-12-22_committee speed.py $m; done
  for m in weighted full; do go $N 2026-12-22_reduction timing.py $m; done
done
touch $O/speed_done
