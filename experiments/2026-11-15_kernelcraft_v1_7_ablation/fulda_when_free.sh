#!/usr/bin/env bash
# 本地运行:等 fulda GPU 上没有其他计算进程后,启动 V1-7 消融,结束后做 ncu 计数器权限探测(K32 N=1000 B1/B3 各 1 步)。
set -uo pipefail
D=/home/ruigengji/molink/experiments/2026-11-15_kernelcraft_v1_7_ablation
H=cyanus@192.168.4.199
while true; do
  apps=$(ssh -o ConnectTimeout=10 $H 'nvidia-smi --query-compute-apps=pid --format=csv,noheader' 2>/dev/null || echo "ssh-fail")
  if [ -z "$apps" ]; then break; fi
  echo "$(date +%T) fulda 忙:$apps" >> $D/fulda_wait.log
  sleep 60
done
echo "$(date +%T) fulda 空闲,启动" >> $D/fulda_wait.log
ssh $H 'bash -c "cd /home/ruigengji/molink && setsid nohup bash -c \"experiments/2026-11-15_kernelcraft_v1_7_ablation/run_v17.sh fulda-5090 experiments/2026-11-15_kernelcraft_v1_6_cost/consts_fulda_pw.json; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler; for v in B1 B3; do /usr/local/cuda/bin/ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread,launch__grid_size --csv /home/ruigengji/miniforge3/envs/openmm_dev/bin/python experiments/2026-11-15_kernelcraft_v1_7_ablation/ncu_probe.py K32 1000 \\\$v 1 experiments/2026-11-15_kernelcraft_v1_6_cost/consts_fulda_pw.json > experiments/2026-11-15_kernelcraft_v1_7_ablation/ncu_fulda_K32_N1000_\\\$v.csv 2>&1; done; echo NCU DONE\" > experiments/2026-11-15_kernelcraft_v1_7_ablation/run_fulda.log 2>&1 < /dev/null & echo \$!"' > $D/fulda_pid.tmp &
sleep 10  # ssh 会等远端作业结束才返回(HANDOFF_2026-11-14 §5),PID 先行写出,不等它
echo "$(cat $D/fulda_pid.tmp) fulda bash-c 外壳(run_v17.sh fulda-5090 + ncu 探测) $(date +%F_%T)" >> $D/pids.txt
echo "$(date +%T) 已启动 PID $(cat $D/fulda_pid.tmp)" >> $D/fulda_wait.log
