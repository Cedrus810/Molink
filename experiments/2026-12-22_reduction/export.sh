#!/bin/bash
# 第二个 pair_mlp(随机权重,种子 20261222,只用来让两个模型的力不同)的参数与三种导出(CPU)。用法:export.sh [输出目录,缺省 models]
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-22_reduction; O=$(realpath -m "${1:-$H/models}"); mkdir -p "$O"; cd $R
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R; PY=$HOME/miniforge3/envs/openmm_dev/bin/python
$PY - "$O" <<'P'
import json, sys
import numpy as np
from molink.jaxmlp.models import pair_mlp
sp = [str(x) for x in np.load("experiments/2026-11-25_jaxmlp_base/pair_mlp_params.npz")["species"]]
pair_mlp.make_params(f"{sys.argv[1]}/pair_b.npz", sp, 20261222)
json.dump({"params": f"{sys.argv[1]}/pair_b.npz"}, open(f"{sys.argv[1]}/pair_b.json", "w"))
P
I=$R/experiments/2026-11-19_dpa4_openmm/inputs
ex() { $PY -m molink.jaxmlp.export --cfg $HOME/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz --case cubic --model molink.jaxmlp.models.pair_mlp:load \
  --model-config "$O/pair_b.json" --quantities virial,atom_energies --eval-pos $I/cubic_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic --pair-capacity 9000 "$@" | tail -1; }
ex --capacity 46665 --out "$O/pair_x" & ex --shared-edges --out "$O/pair_y" & ex --shared-vec --out "$O/pair_v" & wait
