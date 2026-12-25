#!/bin/bash
# export.sh <naive|cueq>:naive 在 CPU 上;cueq 要在 180 的 GPU 上(openmm_dev_cueq 只读)。496 = 32·31/2,区域内的对不会更多。reg = 34078 原子里的配体;alone = 单独 32 个原子(对照)
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; M=$R/experiments/2026-12-22_tyk2_mlmm/models; cd $R
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
ex() { $HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --periodic --capacity 496 --pair-capacity 496 "$@" 2>&1 | tail -2; }
S=$(python3 -c "import json; print(','.join(json.load(open('$M/region.json'))['symbols']))")
if [[ $1 == naive ]]; then export JAX_PLATFORMS=cpu; C=$R/experiments/2026-12-22_virial/mace_naive.json; B="--quantities virial,atom_energies --eval-box $M/box.npy --eval-tags a"
  ex --model-config $C --region $M/region.json $B --eval-pos $M/pos_min.npy --out $M/mace_reg & ex --model-config $C --symbols "$S" $B --eval-pos $M/pos_lig_min.npy --out $M/mace_alone & wait
else export XLA_PYTHON_CLIENT_PREALLOCATE=false CUEQUIVARIANCE_OPS_U1D_ALGOS=4; ex --model-config $R/experiments/2026-12-03_mace_jax/mace_cueq.json --region $M/region.json --custom-call-lib cueq --out $M/mace_regcueq; fi
