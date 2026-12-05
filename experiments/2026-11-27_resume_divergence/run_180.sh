#!/bin/bash
# 180 冒烟（2080 Ti），不可续跑：probe_resume.py，四种组合各 N1 + 300 步。
set -uo pipefail
D=/home/ruigengji/molink/experiments/2026-11-27_resume_divergence
ENV=/home/canna/miniforge3/envs/openmm_dev
rm -f $D/exit.txt
trap 'rc=$?; printf "exit=%s\n" "$rc" > $D/exit.txt' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > $D/run.txt
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR=$ENV/lib/plugins
$ENV/bin/python $D/probe_resume.py $D/result.txt 300 > $D/console.log 2>&1
