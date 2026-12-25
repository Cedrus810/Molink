#!/bin/bash
# 新构建的回归(180;冒烟,不可续跑)。用法:run_regress_180.sh jax|plugin <插件 stamp>
#   jax     沿用 2026-12-16_shared_edges 的 contract_check.py、vcheck.py(cubic / big),库换成 2026-12-22 的
#   plugin  2026-12-16_module_dataflow 的 run.sh test(4 个 C++ 测试新旧对比 + check.py)与 run_e2e.sh
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT=${MOLINK_ROOT:-$HOME/molink}; ENV=$HOME/miniforge3/envs/openmm_dev
WHAT="$1"; STAMP="${2:?stamp}"; SE="$ROOT/experiments/2026-12-16_shared_edges"; MD="$ROOT/experiments/2026-12-16_module_dataflow"
rc=0
if [[ "$WHAT" == plugin ]]; then
  bash "$MD/run.sh" test "$STAMP" || rc=1
  bash "$MD/run_e2e.sh" "$STAMP" || rc=1
  cat "$MD/runs/$STAMP/cpp_summary.txt"; grep -c PASS "$MD/runs/$STAMP/check.txt"; tail -n 2 "$MD/runs/$STAMP/check.txt"
  tail -n 1 "$MD/runs/$STAMP/e2e/attach_check.txt"; cat "$MD/runs/$STAMP/e2e/compare.txt"
  exit "$rc"
fi
B="$ROOT/projects/openmm-kokkos/build/df-$STAMP"; OUT="$H/regress_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export PYTHONPATH="$B/cuda/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so \
  PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
  JAX_LIB="$ROOT/build/jax_mlp-20261222/libmolink_jax_mlp.so" EB_LIB="$ROOT/build/edge_builder-20261222/libmolink_edge_builder.so"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$SE/contract_check.py" "$JAX_LIB" "$EB_LIB" "$SE" "$B/dataflow_probe/libmolink_dataflow_probe_cuda.so" \
  "$ROOT/projects/openmm-kokkos/build/df-20261216T142058/dataflow_probe/libmolink_dataflow_probe_cuda.so" > "$OUT/contract.txt" 2> "$OUT/contract.err" || rc=1
for c in "cubic x_compact v_shared x_compact/cpu_ref_cubic.npz 9000" "big big/x_compact big/v_shared big/x_compact/cpu_ref_big.npz 72000"; do
  read -r sys xd vd ref e <<< "$c"
  LD_PRELOAD="$SHIM" "$ENV/bin/python" "$SE/vcheck.py" "$sys" "$SE/$xd" "$SE/$vd" "$SE/$ref" "$e" 0.5 "$OUT/vcheck_$sys.json" \
    > "$OUT/vcheck_$sys.txt" 2> "$OUT/vcheck_$sys.err" || rc=1
done
echo "$OUT"; grep -hE 'PASS|FAIL' "$OUT"/*.txt | cut -c1-230
exit "$rc"
