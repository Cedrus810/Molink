#!/bin/bash
# 新构建的回归(冒烟,不可续跑)。用法:run_regress.sh old|jax|kc|cli|hir|plugin <插件 stamp> <tag>
#   old   旧模块库(2026-12-16)+ 新插件:契约、边向量验收(V1 向后兼容)     jax  新模块库:同样两套 + 12-22 同源错接
#   kc    KERNELCRAFT 新模块:p2 e2e;两个 Context 注错(登记的旧检查全部关掉,只靠 check_status)
#   cli   molink run:探针第 170 次力评估起报错 -> 退出码 1,停在上一个 checkpoint
#   hir   HamiltonianIR 准入:f64 探针带维里与每原子能量                     plugin  2026-12-16_module_dataflow 的 C++ 新旧对比 + e2e
set -eo pipefail
W="$1"; H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/env_180.sh" "$2" "$3"
OUT="$H/regress_$W"; rm -rf "$OUT"; mkdir -p "$OUT"; PY="$ENV/bin/python"; rc=0
SE="$ROOT/experiments/2026-12-16_shared_edges"; MD="$ROOT/experiments/2026-12-16_module_dataflow"
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; echo "$B $T"; } > "$OUT/run.txt"
run() { local n="$1"; shift; "$@" > "$OUT/$n.txt" 2> "$OUT/$n.err" && echo "$n OK" || { echo "$n rc=$?"; tail -n 4 "$OUT/$n.err"; rc=1; }; }
case "$W" in
old|jax)
  [[ $W == old ]] && export JAX_LIB="$OLD_JAX_LIB" EB_LIB="$OLD_EB_LIB"
  export LD_PRELOAD="$SHIM"
  run contract "$PY" "$SE/contract_check.py" "$JAX_LIB" "$EB_LIB" "$SE" "$B/dataflow_probe/libmolink_dataflow_probe_cuda.so" \
    "$ROOT/projects/openmm-kokkos/build/df-20261216T142058/dataflow_probe/libmolink_dataflow_probe_cuda.so"
  run vcheck_cubic "$PY" "$SE/vcheck.py" cubic "$SE/x_compact" "$SE/v_shared" "$SE/x_compact/cpu_ref_cubic.npz" 9000 0.5 "$OUT/vcheck_cubic.json"
  run vcheck_big "$PY" "$SE/vcheck.py" big "$SE/big/x_compact" "$SE/big/v_shared" "$SE/big/x_compact/cpu_ref_big.npz" 72000 0.5 "$OUT/vcheck_big.json"
  [[ $W == old ]] || run provenance "$PY" "$ROOT/experiments/2026-12-22_edge_provenance/provenance_check.py" new "$OUT/provenance.json" ;;
kc)
  export LD_PRELOAD="$SHIM" KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi16"; M="$ROOT/build/kc_module-abi16-$T/libkernelcraft_module.so"
  run e2e "$PY" "$ROOT/experiments/2026-12-16_kc_p2/e2e.py" "$M" "$OUT" 300
  run two_contexts "$PY" "$H/kc_two_contexts.py" "$OUT/tc" "$M" ;;
cli) run cli "$PY" "$H/cli_check.py" "$OUT" ;;
hir) export PYTHONPATH="$PYTHONPATH:$H"; run hir "$PY" "$H/hir_check.py" "$OUT" ;;
plugin)
  run cpp bash "$MD/run.sh" test "$S"; run e2e bash "$MD/run_e2e.sh" "$S"
  cat "$MD/runs/$S/cpp_summary.txt"; tail -n 2 "$MD/runs/$S/check.txt"; cat "$MD/runs/$S/e2e/compare.txt" ;;
esac
grep -hE 'FAIL|ALL PASS' "$OUT"/*.txt | cut -c1-220 || true
exit "$rc"
