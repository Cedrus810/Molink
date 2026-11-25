#!/bin/bash
# 任务 3 第 2 步:DPA4 压实版导出(C2 = 15837,count_pairs.py)与溢出负对照(C2 = 12476 = cubic 截断内对数 − 10)。181 只用 CPU。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs
DPY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT
cd "$ROOT"
new() { $DPY -m molink.jaxmlp.export --model molink.jaxmlp.models.dpa4:load --model-config "$HERE/dpa4.json" \
    --cfg $P/cfg.npz --case cubic --capacity 46665 "$@"; }
new --pair-capacity 15837 --out "$HERE/new_cubic_c2" --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy \
    --eval-tags cubic,md > "$HERE/new_cubic_c2.log" 2>&1
new --pair-capacity 12476 --out "$HERE/new_cubic_c2bad" > "$HERE/new_cubic_c2bad.log" 2>&1
grep -h -E "exported|reference" "$HERE/new_cubic_c2.log" "$HERE/new_cubic_c2bad.log"
