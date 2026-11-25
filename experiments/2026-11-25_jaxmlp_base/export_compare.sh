#!/bin/bash
# 任务 1 第 7 步(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md):旧 export_dpa4.py 与新 molink.jaxmlp.export 各导出一次 DPA4,比 model.mlir 与 CPU 参照。
# ONLY_NEW=1 时只重导新工具(旧的已有)。181 只用 CPU;openmm_dpa4c 只读使用(有 deepmd)。冒烟,不可续跑(重跑覆盖)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs
CK=/home/ruigengji/MLP/DPA4/DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt
DPY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
echo "{\"ckpt\": \"$CK\", \"charge_spin\": [0, 1]}" > "$HERE/dpa4.json"
cd "$ROOT"
old() { $DPY -I sdk/examples/jax_dpa4/export_dpa4.py --ckpt $CK "$@"; }
new() { PYTHONPATH=$ROOT $DPY -m molink.jaxmlp.export --model molink.jaxmlp.models.dpa4:load --model-config "$HERE/dpa4.json" "$@"; }
W=(--symbols O,H,H,O,H,H --capacity 15 --eval-pos $I/edge_in_pos.npy,$I/edge_out_pos.npy --eval-tags edge_in,edge_out)
C=(--cfg $P/cfg.npz --case cubic --capacity 46665 --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic,md)
[[ "${ONLY_NEW:-}" ]] || old "${W[@]}" --out "$HERE/old_water2" > "$HERE/old_water2.log" 2>&1
new "${W[@]}" --out "$HERE/new_water2" > "$HERE/new_water2.log" 2>&1
[[ "${ONLY_NEW:-}" ]] || old "${C[@]}" --out "$HERE/old_cubic" > "$HERE/old_cubic.log" 2>&1
new "${C[@]}" --out "$HERE/new_cubic" > "$HERE/new_cubic.log" 2>&1
[[ "${ONLY_NEW:-}" ]] || old "${W[@]}" --pair-capacity 12 --out "$HERE/old_water2_c2" > "$HERE/old_water2_c2.log" 2>&1
new "${W[@]}" --pair-capacity 12 --out "$HERE/new_water2_c2" > "$HERE/new_water2_c2.log" 2>&1
for c in water2 cubic water2_c2; do
  if cmp -s "$HERE/old_$c/model.mlir" "$HERE/new_$c/model.mlir"; then echo "$c: MLIR_IDENTICAL"; else echo "$c: MLIR_DIFFERS ($(diff "$HERE/old_$c/model.mlir" "$HERE/new_$c/model.mlir" | grep -c '^[<>]') lines)"; fi
done
$DPY - "$HERE" <<'PY'
import glob, os, sys
import numpy as np
h = sys.argv[1]
for f in sorted(glob.glob(os.path.join(h, "old_*", "cpu_ref_*.npz"))):
    g = f.replace("/old_", "/new_")
    a, b = np.load(f), np.load(g)
    print(f"{os.path.relpath(f, h)}: E equal {bool(a['E'] == b['E'])}, F equal {bool(np.array_equal(a['F'], b['F']))}")
PY
echo done
