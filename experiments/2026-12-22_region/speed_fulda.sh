#!/bin/bash
# host-b:编译并测速度。speed_fulda.sh <naive|cueq|committee>
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-22_region; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9; O=$H/out
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
if [[ $1 != naive ]]; then CUE=:$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12; fi
source $R/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; export LD_PRELOAD_=$SHIM$CUE PYTHONPATH="$H:$PYTHONPATH"; PY="$ENV/bin/python"; cd $H
run() { LD_PRELOAD=$LD_PRELOAD_ $PY "$@" 2>> $O/speed_fulda.err; }
case $1 in
  naive) bash compile.sh; for r in 1 2; do run speed.py mm; run speed.py mace_reg_sm_120; done;;
  cueq) S=models/mace_regcueq; D=${S}_sm_120; mkdir -p $D; cp $S/{model.mlir,compile_options.pb,cueq_plans.json} $D/
    $PY - $S/cueq_plans.txt $D/cueq_plans.txt $R/experiments/2026-12-16_shared_edges/fulda/plan_path_map.txt $S/meta.json $D/meta.json <<'P'
import json, sys
a, b, m, x, y = sys.argv[1:]
t = open(a).read()
for l in open(m).read().splitlines():
    k, v = l.split("|"); assert k in t, k; t = t.replace(k, v)
open(b, "w").write(t); j = json.load(open(x)); j["arch"] = "sm_120"; json.dump(j, open(y, "w"), indent=1)
P
    LD_PRELOAD=${CUE#:} $R/experiments/2026-12-04_mace_fulda/build/jaxc $MOLINK_PJRT_PLUGIN $D/model.mlir $D/compile_options.pb $D/model.pjrt $D/cueq_plans.txt > $D/jaxc.log 2>&1; echo "$D jaxc=$?"
    for r in 1 2; do run speed.py mace_regcueq_sm_120; done;;
  committee) cd ../2026-12-22_committee; for r in 1 2; do for k in dpa4 mace both both_conc; do run speed.py $k; done; done;;
esac
