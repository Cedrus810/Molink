#!/bin/bash
# MACE cueq(uniform_1d)带维里与每原子能量的导出,180 的 2080 Ti 上 lower(openmm_dev_cueq 只读);配置同 2026-12-16 mace/v_shared。
set -eo pipefail
ROOT=${MOLINK_ROOT:-$HOME/molink}; V=$ROOT/experiments/2026-12-22_virial; cd "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT CUEQUIVARIANCE_OPS_U1D_ALGOS=4
$HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load \
  --model-config $ROOT/experiments/2026-12-03_mace_jax/mace_cueq.json --cfg $HOME/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz --case cubic \
  --quantities virial,atom_energies --shared-vec --pair-capacity 15837 --custom-call-lib cueq --out $V/models/mace_cueq_v > $V/out/export_mace_cueq.txt 2>&1
cp $V/models/mace_v/cpu_ref_cubic.npz $V/models/mace_cueq_v/   # 参照:同一权重的 naive 版 CPU 结果
