#!/bin/bash
# DPA4 / MACE 的 shared_vec 导出(docs/MODULE_DATAFLOW_DESIGN.md §10;2026-12-16,用户:"开干 fulda 拿着")。
#   dpa4:kasuga01 CPU,openmm_dpa4c 只读使用,E = 15837(同 dpa4_shared);参照与压实版 CPU 参照对比
#   mace:180 2080 Ti 上 lower(openmm_dev_cueq 只读使用),配置同 mace/export_180.sh
# 用法:export_vec_heavy.sh dpa4|mace。冒烟,不可续跑。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs
cd "$ROOT"
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
if [[ $1 == dpa4 ]]; then
  J=$ROOT/experiments/2026-11-25_jaxmlp_base
  JAX_PLATFORMS=cpu PYTHONPATH=$ROOT /home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python -m molink.jaxmlp.export \
    --model molink.jaxmlp.models.dpa4:load --model-config $J/dpa4.json --cfg $P/cfg.npz --case cubic --shared-vec \
    --pair-capacity 15837 --out "$H/dpa4_vec" --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy \
    --eval-tags cubic,md > "$H/build/export_dpa4_vec.log" 2>&1
else
  X=$ROOT/experiments/2026-12-03_mace_jax
  { date -Is; hostname; uptime; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; } > "$H/mace/export_vec.txt"
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$ROOT:$X CUEQUIVARIANCE_OPS_U1D_ALGOS=4 \
    /home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model mace_cueq:load \
    --model-config "$X/mace_cueq.json" --cfg $P/cfg.npz --case cubic --shared-vec --pair-capacity 15837 \
    --custom-call-lib cueq --out "$H/mace/v_shared" > "$H/mace/export_vec.log" 2>&1
  echo "exit=$?" >> "$H/mace/export_vec.txt"
fi
