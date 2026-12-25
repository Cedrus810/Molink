#!/bin/bash
# export.sh <naive|cueq>:溶液腿(6221 原子)的配体模型。naive 在 CPU 上;cueq 要 2080 Ti(180 / 181 / 183)。结合态的用 2026-12-22_tyk2_mlmm/models 里现成的。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-23_tyk2_fe; cd $R
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
ex() { $HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --periodic --capacity 496 --pair-capacity 496 --region $H/models/solvent_region.json "$@" 2>&1; }
if [[ $1 == naive ]]; then JAX_PLATFORMS=cpu ex --model-config $R/experiments/2026-12-22_virial/mace_naive.json --out $H/models/solvent_naive
else XLA_PYTHON_CLIENT_PREALLOCATE=false CUEQUIVARIANCE_OPS_U1D_ALGOS=4 ex --model-config $R/experiments/2026-12-03_mace_jax/mace_cueq.json --custom-call-lib cueq --out $H/models/solvent_cueq; fi
