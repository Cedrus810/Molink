#!/bin/bash
# run.sh compile | equil | timing <腿> | prepare <腿> <输出目录> <λ 列表> <取样步数> | window <腿> <输出目录> <窗口号> <总步数> | analyze <输出目录> <丢掉的帧数>
# 腿 = solvent | complex。window 重跑同一条命令就接着上次的恢复点。host-b 用 cuEquivariance 版模型,2080 Ti 用普通版。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-23_tyk2_fe; CX=$R/experiments/2026-12-22_tyk2_mlmm; RT=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
source $R/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; export PYTHONPATH="$H:$PYTHONPATH"; cd $H; PY=$ENV/bin/python
CUE=; [[ -d $RT ]] && CUE=:$RT/nvrtc/libnvrtc.so.12:$RT/cublas/libcublasLt.so.12:$RT/cublas/libcublas.so.12
py() { LD_PRELOAD=$SHIM$CUE $PY "$@"; }
MF=$R/molink/forces/manifests/compose.yaml
case $1 in
  compile) if [[ -d $RT ]]; then A=sm_120; K=cueq; J=$R/experiments/2026-12-04_mace_fulda/build/jaxc; else A=sm_75; K=naive; J=$R/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; fi
    S=models/solvent_$K; D=${S}_$A; mkdir -p $D; cp $S/{model.mlir,compile_options.pb} $D/; P=()
    $PY -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $S/meta.json $D/meta.json $A
    if [[ $K == cueq ]]; then cp $S/cueq_plans.json $D/; P=($D/cueq_plans.txt); $PY - $S/cueq_plans.txt $D/cueq_plans.txt $R/experiments/2026-12-16_shared_edges/fulda/plan_path_map.txt <<'P'
import sys
t = open(sys.argv[1]).read()
for l in open(sys.argv[3]).read().splitlines():
    k, v = l.split("|"); assert k in t, k; t = t.replace(k, v)
open(sys.argv[2], "w").write(t)
P
    fi
    LD_PRELOAD=${CUE#:} $J $MOLINK_PJRT_PLUGIN $D/model.mlir $D/compile_options.pb $D/model.pjrt "${P[@]}" > $D/jaxc.log 2>&1; echo "$D jaxc=$?";;
  equil) LEG=solvent py fe.py equil;;
  timing) LEG=$2 py fe.py timing 1000;;
  mts) LEG=complex py mts_tyk2.py $2;;
  prepare) mkdir -p "$(dirname "$3")"; LEG=$2 py fe.py spec $3.json; py -m molink.cli fe prepare --spec $3.json --parameter lam --lambdas "$4" --every $5 --out $3;;
  window) W=$3/w$(printf %02d $4); LEG=$2 py -m molink.cli run --manifest $MF --instance $W/spec.json --driver fe:driver --total-steps $5 --out $W/run;;
  analyze) $PY -m molink.cli fe analyze $2 --temperature 300 --skip $3;;
  *) echo "不认识的命令 $1" >&2; exit 2;;
esac
