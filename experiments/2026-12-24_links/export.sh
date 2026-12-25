#!/bin/bash
# MACE-OFF24 medium(naive,CPU 上 lower)三份:x = 按边,y = 共享边(边表容量 6 = 4·3/2),alone = 单独 5 个原子
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-24_links; O=$R/experiments/2026-12-22_region/models; M=$H/models; cd $R
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R; PY=$HOME/miniforge3/envs/openmm_dev_cueq/bin/python; $PY $H/prepare.py
ex() { $PY -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config $R/experiments/2026-12-22_virial/mace_naive.json --periodic --eval-box $O/box.npy --eval-tags a "$@" 2>&1 | tail -3; }
ex --region $M/region.json --quantities virial,atom_energies --capacity 6 --pair-capacity 6 --eval-pos $O/pos.npy --out $M/x &
ex --region $M/region.json --quantities virial,atom_energies --shared-edges --pair-capacity 6 --superset-capacity 6 --eval-pos $O/pos.npy --out $M/y &
ex --symbols C,H,H,H,H --quantities virial,atom_energies --capacity 10 --pair-capacity 10 --eval-pos $M/pos5.npy --out $M/alone & wait
