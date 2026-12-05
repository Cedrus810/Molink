#!/bin/bash
# fulda 5090（用户 2026-11-27"你直接 写 fulda  别用 180 冒"），不可续跑：probe_controls.py。
set -uo pipefail
D=/home/ruigengji/molink/experiments/2026-11-27_resume_divergence
ENV=/home/canna/miniforge3/envs/openmm_dev
rm -f $D/exit_fulda.txt
trap 'rc=$?; printf "exit=%s\n" "$rc" > $D/exit_fulda.txt' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > $D/run_fulda.txt
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR=$ENV/lib/plugins
$ENV/bin/python $D/probe_controls.py $D/controls_fulda.txt 100 > $D/console_fulda.log 2>&1
