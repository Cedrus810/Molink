#!/usr/bin/env bash
# B2-5 第 1 步(kasuga01 2080 Ti,openmm_dev_cueq 只读使用):cueq 探针模型经正式导出器导出(边表动态),附 CPU naive 参照。
# 变体:dtype float64(uniform_1d math_dtype 与 model/ 不同,plan 结构不同),用于"同一进程两个不同 cueq 模型"测试。
set -euo pipefail
cd /home/ruigengji/molink
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/ruigengji/molink:/home/ruigengji/molink/experiments/2026-12-03_cueq_probe
/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model cueq_probe_model:load \
  --model-config /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/b2_5/probe64.json --cfg /home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz --case cubic --capacity 46665 --pair-capacity 15837 \
  --custom-call-lib cueq --out /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/b2_5/model_f64 \
  --eval-pos /home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy,/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/md_pos.npy --eval-box /home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_box.npy --eval-tags cubic,md
