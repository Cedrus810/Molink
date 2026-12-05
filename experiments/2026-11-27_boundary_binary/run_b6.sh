#!/bin/bash
# B6（openmm-ES docs/design_opes_gpu_table.md）：MOLINKForce 表只上传改过的段 + setTableValuesRange。冒烟，不可续跑。
#   run_b6.sh build             181 只用 CPU 编译（-j8），插件到 projects/openmm-kokkos/build/b6-<stamp>/（同 run_async.sh build）
#   run_b6.sh test <stamp>      180（2080 Ti）：已有 4 个 C++ 测试新旧构建对比（旧 = async-20261124T204854）+ b6_check.py
#                               + 计时（新构建 setTableValuesRange；旧构建整表 setTableValues）。输出 runs/<stamp>/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
OLD="$SNAP/build/async-20261124T204854"
MODE="${1:?build | test <stamp>}"
if [[ "$MODE" == build ]]; then
  set +u; source "$SNAP/env.sh"; set -u
  COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
  STAMP="$(date +%Y%m%dT%H%M%S)"
  OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
  B="$SNAP/build/b6-$STAMP"
  trap 'rc=$?; printf "build exit=%s\n" "$rc" > "$OUT/build_exit.txt"' EXIT
  { date -Is; hostname; uptime; echo "build=$B"; } > "$OUT/build.txt"
  cmake -S "$ROOT/sdk/examples/abi_probe" -B "$B/abi_probe" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
      -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/probe_configure.log" 2>&1
  cmake --build "$B/abi_probe" --parallel 8 > "$OUT/probe_build.log" 2>&1
  cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
      -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_PYTHON=ON \
      -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
  cmake --build "$B/cuda" --parallel 8 --target _molinkforce test_multi_module_cuda test_neighbor_pairs_cuda \
      test_abi_module_cuda test_molink_serialization_cuda > "$OUT/cuda_build.log" 2>&1
  echo "[$(date -Is)] built" >> "$OUT/build.txt"
  echo "$STAMP"
  exit 0
fi
STAMP="${2:?stamp}"
B="$SNAP/build/b6-$STAMP"
grep -q "build exit=0" "$HERE/runs/$STAMP/build_exit.txt" || { echo "build $STAMP not finished" >&2; exit 1; }
OUT="$HERE/runs/$STAMP"
ENV=/home/canna/miniforge3/envs/openmm_dev
rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "new=$B old=$OLD"; } > "$OUT/run.txt"
run_test() {  # build prefix test
  local rc=0 build="$1" pre="$2" t="$3"
  (cd "$build/cuda" && OPENMM_KOKKOS_PLUGIN_DIR="$build/cuda/plugins" \
      MOLINK_ABI_PROBE_LIB="$build/abi_probe/libmolink_abi_probe_cuda.so" "./$t") > "$OUT/${pre}_$t.txt" 2>&1 || rc=$?
  printf 'test exit=%s\n' "$rc" >> "$OUT/${pre}_$t.txt"
}
: > "$OUT/cpp_summary.txt"
for t in test_multi_module_cuda test_neighbor_pairs_cuda test_abi_module_cuda test_molink_serialization_cuda; do
  run_test "$OLD" old "$t"
  run_test "$B" new "$t"
  if diff <(grep -v -i -E 'µs|us/|ms|time|elapsed|took|build/' "$OUT/old_$t.txt") \
          <(grep -v -i -E 'µs|us/|ms|time|elapsed|took|build/' "$OUT/new_$t.txt") > "$OUT/diff_$t.txt"; then
    echo "$t: same as old build" >> "$OUT/cpp_summary.txt"
  else
    echo "$t: DIFFERS (see diff_$t.txt)" >> "$OUT/cpp_summary.txt"
  fi
done
rc=0
PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
  "$ENV/bin/python" "$HERE/b6_check.py" "$B/abi_probe/libmolink_abi_probe_cuda.so" > "$OUT/b6_check.txt" 2>&1 || rc=$?
echo "b6_check exit=$rc" >> "$OUT/b6_check.txt"
PYTHONPATH="$OLD/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$OLD/cuda/plugins" \
  "$ENV/bin/python" "$HERE/b6_check.py" "$OLD/abi_probe/libmolink_abi_probe_cuda.so" --timing-only > "$OUT/b6_timing_old.txt" 2>&1 || true
exit "$rc"
