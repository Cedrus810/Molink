#!/bin/bash
# D2(180,openmm_dev_cueq 只读使用):库内 MACE 适配器的真实 cueq 导出,与 2026-12-16 的 v_shared 逐字比较;核对 vendor_ops.json。
set -eo pipefail
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_compose; ROOT=${MOLINK_ROOT:-$HOME/molink}; cd "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT CUEQUIVARIANCE_OPS_U1D_ALGOS=4
$HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config "$ROOT/experiments/2026-12-03_mace_jax/mace_cueq.json" \
  --cfg $HOME/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz --case cubic --shared-vec --pair-capacity 15837 --custom-call-lib cueq --out "$H/d2/cueq_new" 2>&1 | tail -n 1
O="$ROOT/experiments/2026-12-16_shared_edges/mace/v_shared"
cmp "$O/model.mlir" "$H/d2/cueq_new/model.mlir" && cmp "$O/cueq_plans.txt" "$H/d2/cueq_new/cueq_plans.txt" && echo "HLO and plans identical to 2026-12-16"
env -u CUEQUIVARIANCE_OPS_U1D_ALGOS $HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.vendor check "$H/d2/cueq_new" | cut -c1-160 || true
