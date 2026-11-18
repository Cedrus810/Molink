#!/usr/bin/env bash
# 本地运行:等 fulda GPU 上没有任何计算进程后再启动 A3(检查与启动分开,检查不过就不启动)。
set -uo pipefail
D=/home/ruigengji/molink/experiments/2026-11-15_jaxpbsa_observer_acceptance
H=cyanus@192.168.4.199
while true; do
  apps=$(ssh -o ConnectTimeout=10 $H 'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader' 2>/dev/null || echo "ssh-fail")
  if [ -z "$apps" ]; then break; fi
  echo "$(date +%T) fulda 忙:$apps" >> $D/out/a3_fulda_wait.log
  sleep 60
done
echo "$(date +%T) fulda 空闲,启动 A3" >> $D/out/a3_fulda_wait.log
ssh $H "bash -c 'cd /home/ruigengji/molink && setsid nohup env PYTHONDONTWRITEBYTECODE=1 /home/ruigengji/miniforge3/envs/openmm_dev/bin/python experiments/2026-11-15_jaxpbsa_observer_acceptance/a3_overhead.py experiments/2026-11-15_jaxpbsa_observer_acceptance/out/a3_fulda.jsonl --steps 200000 --repeats 3 > experiments/2026-11-15_jaxpbsa_observer_acceptance/out/a3_fulda.log 2>&1 < /dev/null & echo \$!'" > $D/out/a3_fulda_pid.tmp &
sleep 10  # ssh 会等远端作业结束才返回,PID 先读出来
echo "$(cat $D/out/a3_fulda_pid.tmp) fulda a3_overhead.py(20万步×3重复,等空闲后启动) $(date +%F_%T)" >> $D/pids.txt
echo "$(date +%T) 已启动 PID $(cat $D/out/a3_fulda_pid.tmp)" >> $D/out/a3_fulda_wait.log
