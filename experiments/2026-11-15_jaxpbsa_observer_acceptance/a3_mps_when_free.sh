#!/usr/bin/env bash
# 本地运行:等 fulda GPU 上没有任何计算进程后再启动 a3_mps_fulda.sh(检查与启动分开,检查不过就不启动)。同 a3_fulda_when_free.sh。
set -uo pipefail
D=/home/ruigengji/molink/experiments/2026-11-15_jaxpbsa_observer_acceptance
H=cyanus@192.168.4.199
while true; do
  apps=$(ssh -o ConnectTimeout=10 $H 'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader' 2>/dev/null || echo "ssh-fail")
  if [ -z "$apps" ]; then break; fi
  echo "$(date +%T) fulda 忙:$apps" >> $D/out/a3_mps_wait.log
  sleep 60
done
echo "$(date +%T) fulda 空闲,启动 A3-MPS" >> $D/out/a3_mps_wait.log
ssh $H "bash -c 'cd /home/ruigengji/molink && setsid nohup bash experiments/2026-11-15_jaxpbsa_observer_acceptance/a3_mps_fulda.sh > experiments/2026-11-15_jaxpbsa_observer_acceptance/out/a3_mps_fulda.log 2>&1 < /dev/null & echo \$!'" > $D/out/a3_mps_pid.tmp &
sleep 10  # ssh 会等远端作业结束才返回,PID 先读出来
echo "$(cat $D/out/a3_mps_pid.tmp) fulda a3_mps_fulda.sh(私有 MPS daemon;冒烟 2万步×1 + 正式 20万步×3,MPS 30%/优先级1) $(date +%F_%T)" >> $D/pids.txt
echo "$(date +%T) 已启动 PID $(cat $D/out/a3_mps_pid.tmp)" >> $D/out/a3_mps_wait.log
