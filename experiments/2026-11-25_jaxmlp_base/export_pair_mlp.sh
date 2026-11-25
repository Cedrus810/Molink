#!/bin/bash
# 任务 2:生成 pair_mlp 参数并导出(cubic 306 原子,周期,容量 = 全部原子对;不压实)。181 只用 CPU,openmm_dev 只读使用。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT
cd "$ROOT"
$PY -c "from molink.jaxmlp.models import pair_mlp; pair_mlp.make_params('$HERE/pair_mlp_params.npz', ['O', 'H'], 0)"
echo "{\"params\": \"$HERE/pair_mlp_params.npz\"}" > "$HERE/pair_mlp.json"
$PY -m molink.jaxmlp.export --model molink.jaxmlp.models.pair_mlp:load --model-config "$HERE/pair_mlp.json" \
    --cfg $P/cfg.npz --case cubic --capacity 46665 --out "$HERE/pair_cubic" \
    --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic,md
