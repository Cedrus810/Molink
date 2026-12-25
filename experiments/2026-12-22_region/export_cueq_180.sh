#!/bin/bash
# 区域模型的 MACE cueq(uniform_1d)版,180 的 2080 Ti 上 lower(openmm_dev_cueq 只读)。不带维里 / 每原子能量(测速度用)。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; M=$R/experiments/2026-12-22_region/models; cd $R
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R CUEQUIVARIANCE_OPS_U1D_ALGOS=4
$HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config $R/experiments/2026-12-03_mace_jax/mace_cueq.json \
  --periodic --capacity 231 --pair-capacity 231 --region $M/region.json --custom-call-lib cueq --out $M/mace_regcueq 2>&1 | tail -2
