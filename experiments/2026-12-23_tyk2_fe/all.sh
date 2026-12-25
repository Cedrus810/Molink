#!/bin/bash
# all.sh [每窗口步数,缺省 500000 = 1 ns]:host-b 上先结合态、再溶液腿,各 11 个窗口,跑完各自分析。重跑同一条命令 = 续跑。
# 窗口先跑两端和中间。某个窗口失败:记下来,接着跑下一个。
# 跑的时候写本地盘 $L(每 250 步写一行,直接写 NFS 时每步 2.5 ms,几乎全在等写文件),每个窗口跑完同步回 out/(2026-12-25)。
cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-23_tyk2_fe; N=${1:-500000}; L=$HOME/molink_rt/tyk2_fe; mkdir -p $L
for leg in complex solvent; do O=$L/fe_$leg
  if [[ $leg == solvent && ! -f models/solvent_cueq_sm_120/model.pjrt ]]; then bash run.sh compile; fi
  if [[ ! -f $O/windows.json && -f out/fe_$leg/windows.json ]]; then rsync -a out/fe_$leg/ $O/ || exit 1; fi
  if [[ ! -f $O/windows.json ]]; then bash run.sh prepare $leg $O 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 250 || exit 1; rsync -a $O/ out/fe_$leg/; cp $O.json out/; fi
  for k in 0 10 5 2 8 1 3 4 6 7 9; do echo "=== $(date +%T) $leg window $k"; bash run.sh window $leg $O $k $N || echo "FAIL $leg window $k"
    w=w$(printf %02d $k); rsync -a --delete $O/$w/run/ out/fe_$leg/$w/run/ || echo "FAIL sync $leg $w"; done
  bash run.sh analyze $O 200 | tee $O.txt; cp $O.txt out/; cp $O/free_energy.json out/fe_$leg/   # 丢掉前 100 ps
done; echo "=== $(date +%T) all done"
