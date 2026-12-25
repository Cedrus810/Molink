#!/bin/bash
# host-b 5090:编译、验收、计时。run_fulda.sh <pair|dpa4|mace_cueq>;输出 out/fulda_<名字>.txt。旧臂 = 12-16 不带量的导出。
set -o pipefail
CASE=$1; V=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_virial; L=$HOME/molink_rt/cueq-ops-0.10.0_cuda12.9; cd $V/models
export OMP_NUM_THREADS=8; O=$V/out/fulda_$CASE; OLD=$V/../2026-12-16_shared_edges/fulda/models/${CASE%_cueq}_v
exec > $O.txt 2> $O.err; date -Is; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
RUN=(bash $V/run_gpu.sh); N=1000; [[ $CASE == dpa4 ]] && N=300
if [[ $CASE == mace_cueq ]]; then
  # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
  export CUEQUIVARIANCE_OPS_U1D_ALGOS=4 EXTRA_PRELOAD=$L/nvrtc/libnvrtc.so.12:$L/cublas/libcublasLt.so.12:$L/cublas/libcublas.so.12
  S=mace_cueq_v; D=${S}_sm_120; mkdir -p $D; cp $S/{model.mlir,compile_options.pb,cpu_ref_cubic.npz,cueq_plans.json} $D/
  python3 - $S/cueq_plans.txt $D/cueq_plans.txt ../../2026-12-16_shared_edges/fulda/plan_path_map.txt $S/meta.json $D/meta.json <<'P'
import json, sys
a, b, m, x, y = sys.argv[1:]
t = open(a).read()
for l in open(m).read().splitlines():
    k, v = l.split("|"); assert k in t, k; t = t.replace(k, v)
open(b, "w").write(t); j = json.load(open(x)); j["arch"] = "sm_120"; json.dump(j, open(y, "w"), indent=1)
P
  P=$HOME/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
  LD_PRELOAD=$EXTRA_PRELOAD $V/../2026-12-04_mace_fulda/build/jaxc $P $D/model.mlir $D/compile_options.pb $D/model.pjrt $D/cueq_plans.txt > $D/jaxc.log 2>&1; echo "$D jaxc=$?"
elif [[ $CASE == pair ]]; then bash $V/compile.sh pair_x pair_y pair_v; else bash $V/compile.sh ${CASE}_v; fi
date -Is; "${RUN[@]}" check.py $CASE; echo "check rc=$?"; date -Is
NEW=$V/models/${CASE}_v_sm_120
for r in 1 2 3; do for a in "old $OLD 0" "new_off $NEW 0" "new_on $NEW 1"; do set -- $a; echo "time $1 $r: $("${RUN[@]}" step_time.py $2 $3 $N | tail -n 1)"; done; done
date -Is; echo done
