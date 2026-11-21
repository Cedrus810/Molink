#!/bin/bash
# run_mb.sh test 的补跑(fulda): run_mb.sh 的 run_smoke 漏设 MOLINK_ABI_PROBE_LIB, smoke_molinkforce.py 新旧都在开头 KeyError;
# 另用 build_v12(0.8.8: S6 嵌套 combine + S2 pair_share; openmm-ES 窗口 2026-11-20 指定)单独跑 openmm-ES tests/molink/test_molink_cvgraph.py(它需要嵌套 combine, 0.8.7 按设计拒绝)。
# 用法: run_followup.sh <stamp>。输出写进 runs/<stamp>/ 的 fix_*.txt。不可续跑(短)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
ES=/home/ruigengji/openmm-ES
STAMP="${1:?stamp}"
OUT="$HERE/runs/$STAMP"
B="$SNAP/build/mb-$STAMP"
OLD="$SNAP/build/np-20261110T155946"
DHFR="$SNAP/benchmarks/systems/dhfr_explicit"
set +u; source "$SNAP/env.sh"; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
trap 'rc=$?; printf "followup exit=%s\n" "$rc" > "$OUT/followup_exit.txt"' EXIT
echo "[$(date -Is)] followup start $(hostname)" >> "$OUT/run.txt"
for pair in "old:$OLD" "new:$B"; do
    pre="${pair%%:*}"; build="${pair#*:}"; rc=0
    (cd "$build/cuda" && PYTHONPATH="$build/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$build/cuda/plugins" \
        MOLINK_ABI_PROBE_LIB="$build/abi_probe/libmolink_abi_probe_cuda.so" \
        python "$SNAP/python/smoke_molinkforce.py" "$DHFR") > "$OUT/fix_${pre}_smoke_molinkforce.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/fix_${pre}_smoke_molinkforce.txt"
done
rc=0
(cd "$ES" && PYTHONDONTWRITEBYTECODE=1 OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
    OM_ES_MOLINK_MODULES="$ES/experiments/2026-11-20_cvgraph/build_v12" PYTHONPATH="$B/cuda/python:$ES/src" \
    python -m pytest -q -p no:cacheprovider tests/molink/test_molink_cvgraph.py) > "$OUT/fix_new_cvgraph_088.txt" 2>&1 || rc=$?
printf 'test exit=%s\n' "$rc" >> "$OUT/fix_new_cvgraph_088.txt"
{
  for pre in old new; do
    f="$OUT/fix_${pre}_smoke_molinkforce.txt"
    echo "smoke_molinkforce $pre: $(grep -c '\[PASS\]' "$f") PASS, $(grep -c '\[FAIL\]' "$f" || true) FAIL, $(tail -n 1 "$f")"
  done
  if diff <(grep -v -i -E 'ms/step|seconds|elapsed| s\)' "$OUT/fix_old_smoke_molinkforce.txt") \
          <(grep -v -i -E 'ms/step|seconds|elapsed| s\)' "$OUT/fix_new_smoke_molinkforce.txt") > "$OUT/diff_fix_smoke.txt"; then
      echo "smoke_molinkforce old vs new: identical text"
  else
      echo "smoke_molinkforce old vs new: DIFFERENT (diff_fix_smoke.txt)"
  fi
  echo "test_molink_cvgraph.py with build_v12: $(tail -n 2 "$OUT/fix_new_cvgraph_088.txt" | tr '\n' ' ')"
} > "$OUT/followup_summary.txt"
echo "[$(date -Is)] followup done" >> "$OUT/run.txt"
