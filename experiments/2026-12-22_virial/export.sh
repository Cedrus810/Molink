#!/bin/bash
# 导出(CPU):export.sh <same|pair|dpa4|mace>。same = 不带 --quantities,和 12-16 的 model.mlir 逐字比较。
set -eo pipefail
ROOT=${MOLINK_ROOT:-$HOME/molink}; V=$ROOT/experiments/2026-12-22_virial; SE=$ROOT/experiments/2026-12-16_shared_edges
P=$HOME/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks; I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs; J=$ROOT/experiments/2026-11-25_jaxmlp_base
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT; cd "$ROOT"
E=$HOME/miniforge3/envs; Q="--quantities virial,atom_energies"; EV="--eval-pos $I/cubic_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic"
ex() { local py=$1; shift; "$E/$py/bin/python" -m molink.jaxmlp.export --cfg $P/cfg.npz --case cubic "$@"; }
pm=(--model molink.jaxmlp.models.pair_mlp:load --model-config "$J/pair_mlp.json")
case $1 in
  same) ex openmm_dev "${pm[@]}" --capacity 46665 --pair-capacity 9000 --out $V/same/x & ex openmm_dev "${pm[@]}" --shared-edges --pair-capacity 9000 --out $V/same/y & ex openmm_dev "${pm[@]}" --shared-vec --pair-capacity 9000 --out $V/same/v & wait
    for k in x:x_compact y:y_shared v:v_shared; do cmp $V/same/${k%%:*}/model.mlir $SE/${k##*:}/model.mlir && echo "same ${k##*:}"; done;;
  pair) ex openmm_dev "${pm[@]}" $Q $EV --capacity 46665 --pair-capacity 9000 --out $V/models/pair_x & ex openmm_dev "${pm[@]}" $Q $EV --shared-edges --pair-capacity 9000 --out $V/models/pair_y &
    ex openmm_dev "${pm[@]}" $Q $EV --shared-vec --pair-capacity 9000 --out $V/models/pair_v & wait;;
  dpa4) ex openmm_dpa4c --model molink.jaxmlp.models.dpa4:load --model-config $J/dpa4.json $Q $EV --shared-vec --pair-capacity 15837 --out $V/models/dpa4_v &
    ex openmm_dpa4c --model molink.jaxmlp.models.dpa4:load --model-config $J/dpa4.json --shared-vec --pair-capacity 15837 --out $V/same/dpa4 & wait; cmp $V/same/dpa4/model.mlir $SE/dpa4_vec/model.mlir && echo same dpa4_vec;;
  mace) python3 -c "import json; d=json.load(open('$ROOT/experiments/2026-12-03_mace_jax/mace_cueq.json')); d.update(conv='naive', sc='naive'); json.dump(d, open('$V/mace_naive.json','w'))"
    ex openmm_dev_cueq --model molink.jaxmlp.models.mace:load --model-config $V/mace_naive.json $Q $EV --shared-vec --pair-capacity 15837 --out $V/models/mace_v;;
esac
