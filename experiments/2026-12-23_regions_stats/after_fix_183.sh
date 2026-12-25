#!/bin/bash
# 183:jax_mlp 改了边表起点(构建 20261224a)以后的核对。SDK 模板(181 上编好)+ 三项老检查,同时跑。输出 out/183/fix/,汇总 summary.txt,完了 touch done
export JAX_MLP_TAG=20261224a PLUGIN_TAG=20261223d; T=20261223d; R=${MOLINK_ROOT:-$HOME/molink}/experiments; H=$R/2026-12-23_regions_stats; O=$H/out/183/fix; mkdir -p $O; cd $H
one() { local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err < /dev/null; local rc=$?
  echo "$(date +%T) $n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-140)" >> $O/summary.txt; }
sdk() { ( source $R/2026-12-22_reduction/env.sh $T $T; cd $H/out/183; JAX_PLATFORMS=cpu LD_PRELOAD=$SHIM $ENV/bin/python -m molink.cli sdk check site ); }
echo "== $(date -Is) $(hostname)" >> $O/summary.txt
one sdk sdk &
one reduction bash $R/2026-12-22_reduction/run_gpu.sh $T $T check.py &
one virial_pair bash $R/2026-12-22_reduction/run_gpu.sh $T $T $R/2026-12-22_virial/check.py pair &
one region_static bash $R/2026-12-22_region/run_gpu.sh check.py static &
wait
one reserve bash run_gpu.sh $T reserve   # 第一次(12-23)首组 1124 s:再跑一次分清是冷读还是编译
touch $O/done
