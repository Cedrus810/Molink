#!/usr/bin/env bash
# 在 fulda 上执行(由 a3_mps_when_free.sh 经 ssh 启动):起一个**私有 pipe 目录**的 MPS daemon → 冒烟 → 正式 A3(MPS 30 %,优先级 1)→ 正常关 daemon。
# 私有 CUDA_MPS_PIPE_DIRECTORY:只有设了同一目录的进程才会成为 MPS client;别人的进程用默认 /tmp/nvidia-mps,不会连上本 daemon。
# 可续跑:a3_overhead.py 跳过 jsonl 里已有的 (rep, mode, interval, steps);重跑本脚本即可。
set -euo pipefail
cd /home/ruigengji/molink
D=experiments/2026-11-15_jaxpbsa_observer_acceptance
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export CUDA_MPS_PIPE_DIRECTORY=/home/cyanus/molink_mps/pipe
export CUDA_MPS_LOG_DIRECTORY=/home/cyanus/molink_mps/log
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

stop_daemon() { echo quit | nvidia-cuda-mps-control || true; echo "$(date +%T) MPS daemon quit 已发送"; }
nvidia-cuda-mps-control -d
trap stop_daemon EXIT
sleep 2
echo "$(date +%T) MPS daemon 已起,pipe=$CUDA_MPS_PIPE_DIRECTORY control pid=$(cat "$CUDA_MPS_PIPE_DIRECTORY"/nvidia-cuda-mps-control.pid 2>/dev/null || echo ?)"

echo "$(date +%T) 冒烟:2 万步 × 1 次,5 个变体"
"$PY" $D/a3_overhead.py $D/out/a3_mps30_smoke.jsonl --steps 20000 --repeats 1 --mps-percentage 30 --mps-priority 1
echo "$(date +%T) 正式:20 万步 × 3 次"
"$PY" $D/a3_overhead.py $D/out/a3_mps30_fulda.jsonl --steps 200000 --repeats 3 --mps-percentage 30 --mps-priority 1
echo "$(date +%T) A3-MPS ALL DONE"
