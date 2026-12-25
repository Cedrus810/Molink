#!/bin/bash
# run.sh <compile|check.py 的参数…>:180 / host-b。cueq 模型在 host-b 上用本地盘的 cue 运行库。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-22_tyk2_mlmm; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
source $R/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; export PYTHONPATH="$H:$PYTHONPATH"; cd $H
CUE=; [[ -d $L ]] && CUE=:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12
if [[ $1 == compile ]]; then
  [[ -d $L ]] && { A=sm_120; J=$R/experiments/2026-12-04_mace_fulda/build/jaxc; } || { A=sm_75; J=$R/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; }
  for d in mace_reg mace_alone mace_regcueq; do S=models/$d; D=${S}_$A; [[ -f $S/model.mlir ]] || continue; [[ $d != mace_regcueq || -d $L ]] || continue
    mkdir -p $D; cp $S/{model.mlir,compile_options.pb} $D/; P=()
    $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $S/meta.json $D/meta.json $A
    if [[ $d == mace_regcueq ]]; then cp $S/cueq_plans.json $D/; P=($D/cueq_plans.txt); $ENV/bin/python - $S/cueq_plans.txt $D/cueq_plans.txt $R/experiments/2026-12-16_shared_edges/fulda/plan_path_map.txt <<'P'
import sys
t = open(sys.argv[1]).read()
for l in open(sys.argv[3]).read().splitlines():
    k, v = l.split("|"); assert k in t, k; t = t.replace(k, v)
open(sys.argv[2], "w").write(t)
P
    fi
    LD_PRELOAD=${CUE#:} $J $MOLINK_PJRT_PLUGIN $D/model.mlir $D/compile_options.pb $D/model.pjrt "${P[@]}" > $D/jaxc.log 2>&1; echo "$D jaxc=$?"
  done
else LD_PRELOAD=$SHIM$CUE $ENV/bin/python cueq_check.py; fi
