#!/bin/bash
# MACE-OFF24 medium(cueq uniform_1d,FP32)shared_edges 版导出,180 2080 Ti 上 lower(openmm_dev_cueq 只读使用)。
# 配置同 fulda 上的对照模型(experiments/2026-12-03_mace_jax/mace_cueq.json;C2 = 15837 -> E = 15837)。冒烟,不可续跑。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
cd "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT:$X CUEQUIVARIANCE_OPS_U1D_ALGOS=4
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; } > "$H/export.txt"
"$PY" -m molink.jaxmlp.export --model mace_cueq:load --model-config "$X/mace_cueq.json" --cfg $P/cfg.npz --case cubic \
  --shared-edges --pair-capacity 15837 --custom-call-lib cueq --out "$H/y_shared" > "$H/export.log" 2>&1
echo "exit=$?" >> "$H/export.txt"
