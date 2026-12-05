#!/usr/bin/env bash
# MACE-OFF24 medium(JAX + cuequivariance)经 molink.jaxmlp.export 导出两臂(kasuga01 2080 Ti,openmm_dev_cueq 只读使用):
#   cueq  : FP32,conv_tp 与 symmetric contraction 用 uniform_1d,--custom-call-lib cueq
#   naive : FP32,纯 JAX(无 custom_call,格式 /1)
# 容量:C = 46665(306 原子全部对),C2 = 15837(6 Å 内对数 12486 / 12669)。
set -euo pipefail
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
cd "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT:$X
"$PY" -m molink.jaxmlp.export --model mace_cueq:load --model-config "$X/mace_cueq.json" --cfg $P/cfg.npz --case cubic \
  --capacity 46665 --pair-capacity 15837 --custom-call-lib cueq --out "$X/export_cueq"
JAX_PLATFORMS=cpu "$PY" -m molink.jaxmlp.export --model mace_cueq:load --model-config "$X/mace_naive.json" --cfg $P/cfg.npz \
  --case cubic --capacity 46665 --pair-capacity 15837 --out "$X/export_naive"
