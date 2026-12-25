#!/bin/bash
# 183(2080 Ti)慢慢跑:新构建 20261223d 的对错验收(P13、P15、P16),再加 SDK 的 particles 模板(P9)。
# 每项一个输出 out/183/<名字>.{txt,err},汇总 out/183/summary.txt,完了 touch out/183/done。重跑会接着往汇总后面写。
T=20261223d; R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-23_regions_stats; O=$H/out/183; mkdir -p $O; cd $H
one() { local n=$1 t=$(date +%s); shift; "$@" > $O/$n.txt 2> $O/$n.err < /dev/null; local rc=$?
  echo "$(date +%T) $n rc=$rc $(( $(date +%s) - t ))s PASS=$(grep -c '\[PASS\]' $O/$n.txt) FAIL=$(grep -c '\[FAIL\]' $O/$n.txt) | $(tail -n 1 $O/$n.txt | cut -c1-140)" >> $O/summary.txt; }
sdk() { ( export JAX_MLP_TAG=$T; source $R/experiments/2026-12-22_reduction/env.sh $T $T; cd $H/out/183; P=$ENV/bin/python; export JAX_PLATFORMS=cpu
  [[ -d site ]] || $P -m molink.cli sdk new site --kind particles; $P -m molink.cli sdk build site --prefix $HOME/miniforge3/envs/openmm_dev --jobs 2 && LD_PRELOAD=$SHIM $P -m molink.cli sdk check site ); }
echo "== $(date -Is) $(hostname)" >> $O/summary.txt
one prepare bash prepare.sh $T
for k in regions stats run; do one $k bash run_gpu.sh $T $k; done
one sdk sdk
for k in reserve cells; do one $k bash run_gpu.sh $T $k; done
echo "== $(date -Is) end" >> $O/summary.txt; touch $O/done
