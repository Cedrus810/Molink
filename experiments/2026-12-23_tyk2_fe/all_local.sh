#!/bin/bash
# TYK2 自由能,代码、插件、模型、输出全在 host-b 本地盘(只剩 xla 插件和 libstdc++ 还在 NFS 上的生产环境里)。重跑同一条命令 = 续跑
# env_window.txt:run.sh 起的窗口进程的环境变量,原样用,只把 molink 的路径换成本地副本。全部算完才拷回项目目录一次
# 参数:旧循环留下的进程组。它的窗口已经在出步就等它跑完,还卡在启动就停掉
L=$HOME/molink_rt/tyk2_fe; C=$L/code; N=500000; P=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-23_tyk2_fe/out; cd $L
until [[ -f $C/READY ]]; do sleep 2; done; echo "=== $(date +%T) local copy ready"
if [[ -n $1 ]] && pgrep -g $1 > /dev/null; then
  if [[ -f $L/fe_complex/w08/run/states.csv ]]; then while pgrep -g $1 > /dev/null; do sleep 2; done; else kill -- -$1; sleep 3; fi; fi
mapfile -t V < <(sed "/^OLD_\|^LEG=/d; s#${MOLINK_ROOT:-$HOME/molink}/#$C/#g; s#${MOLINK_ROOT:-$HOME/molink}\(:\|\$\)#$C\1#g" $L/env_window.txt)
py() { local leg=$1; shift; (cd $C/experiments/2026-12-23_tyk2_fe && env -i "${V[@]}" LEG=$leg $HOME/miniforge3/envs/openmm_dev/bin/python "$@"); }
done_() { grep -q "\"step\": $N," $1/run/state.json 2>/dev/null; }
for leg in complex solvent; do O=$L/fe_$leg
  if [[ ! -f $O/windows.json ]]; then py $leg fe.py spec $O.json && py $leg -m molink.cli fe prepare --spec $O.json --parameter lam --lambdas 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 --every 250 --out $O || exit 1; fi
  for k in 0 10 5 2 8 1 3 4 6 7 9; do W=$O/w$(printf %02d $k); if done_ $W; then echo "=== $leg window $k already done"; continue; fi
    [[ -f $W/run/state.json ]] || sed -i "s#${MOLINK_ROOT:-$HOME/molink}/#$C/#g" $W/spec.json
    echo "=== $(date +%T) $leg window $k"
    py $leg -m molink.cli run --manifest $C/molink/forces/manifests/compose.yaml --instance $W/spec.json --driver fe:driver --total-steps $N --out $W/run || echo "FAIL $leg window $k"; done
  py $leg -m molink.cli fe analyze $O --temperature 300 --skip 200 2>&1 | tee $O.txt
done; echo "=== $(date +%T) all computed"
rsync -rt fe_complex fe_solvent fe_*.txt fe_*.json $P/ && echo "=== $(date +%T) copied back"; echo "=== ALL DONE"
