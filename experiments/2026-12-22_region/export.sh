#!/bin/bash
# MACE-OFF24 medium(naive,CPU 上 lower):reg = 2269 原子体系里的 22 原子区域;alone = 单独 22 个原子(对照)。231 = 22·21/2,区域内的对不会更多。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; M=$R/experiments/2026-12-22_region/models; cd $R
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
ex() { $HOME/miniforge3/envs/openmm_dev_cueq/bin/python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config $R/experiments/2026-12-22_virial/mace_naive.json \
  --periodic --quantities virial,atom_energies --capacity 231 --pair-capacity 231 --eval-box $M/box.npy --eval-tags a "$@" 2>&1 | tail -2; }
ex --region $M/region.json --eval-pos $M/pos.npy --out $M/mace_reg & ex --symbols "$(python3 -c "import json; print(','.join(json.load(open('$M/region.json'))['symbols']))")" --eval-pos $M/pos22.npy --out $M/mace_alone & wait
