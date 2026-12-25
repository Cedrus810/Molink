#!/bin/bash
# MACE-OFF24 medium(naive),CPU 上导出:ala_x 按边、ala_y 共享边、vallig_x 按边;*_alone = 区域原子 + 显式 H 的单独模型(对照)。容量 = n(n−1)/2
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-24_residue; M=$H/models; cd $R
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R:$H:$HOME/scratch/molink_cue_links; PY=$HOME/miniforge3/envs/openmm_dev/bin/python
[[ -s $M/vallig_ml.xml ]] || $PY $H/prepare.py | tee $H/out/prepare.txt
ex() { local o=$1; shift; [[ -s $M/$o/cpu_ref_a.npz ]] && return 0
  $PY -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config $R/experiments/2026-12-22_virial/mace_naive.json --periodic --quantities virial,atom_energies --eval-box $M/box.npy --eval-tags a --out $M/$o "$@" > $H/out/export_$o.log 2>&1 && echo "$o ok" || { echo "$o FAILED"; tail -5 $H/out/export_$o.log; }; }
ex ala_x --region $M/ala.json --capacity 91 --pair-capacity 91 --eval-pos $M/pos.npy &
ex ala_y --region $M/ala.json --shared-edges --pair-capacity 91 --superset-capacity 91 --eval-pos $M/pos.npy &
ex ala_alone --symbols $(cat $M/ala.symbols) --capacity 120 --pair-capacity 120 --eval-pos $M/ala_alone.npy &
ex vallig_x --region $M/vallig.json --capacity 1275 --pair-capacity 1275 --eval-pos $M/pos.npy &
ex vallig_alone --symbols $(cat $M/vallig.symbols) --capacity 1431 --pair-capacity 1431 --eval-pos $M/vallig_alone.npy & wait
