#!/bin/bash
# P3.1 / P3.2 模块间共享缓冲与依赖图（docs/MODULE_DATAFLOW_DESIGN.md）。用户 2026-12-16："同意吧 继续往下干"。冒烟，不可续跑。
#   run.sh build            kasuga01 只用 CPU 编译（-j8）：插件到 projects/openmm-kokkos/build/df-<stamp>/，同 run_b6.sh build；
#                           另编 abi_probe 与 dataflow_probe 模块
#   run.sh test <stamp>     GPU 机（180，2080 Ti）：4 个 C++ 测试新旧构建对比（旧 = b6-20261127T102558）+ check.py
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
OLD="$SNAP/build/b6-20261127T102558"
MODE="${1:?build | test <stamp>}"
if [[ "$MODE" == build ]]; then
  source "$SNAP/env.sh"
  COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
  STAMP="$(date +%Y%m%dT%H%M%S)"
  OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
  B="$SNAP/build/df-$STAMP"
  trap 'rc=$?; printf "build exit=%s\n" "$rc" > "$OUT/build_exit.txt"' EXIT
  { date -Is; hostname; uptime; echo "build=$B"; } > "$OUT/build.txt"
  for mod in abi_probe dataflow_probe; do
    cmake -S "$ROOT/sdk/examples/$mod" -B "$B/$mod" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
        -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/${mod}_configure.log" 2>&1
    cmake --build "$B/$mod" --parallel 8 > "$OUT/${mod}_build.log" 2>&1
  done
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
B="$SNAP/build/df-$STAMP"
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
  "$ENV/bin/python" "$HERE/check.py" "$B/dataflow_probe/libmolink_dataflow_probe_cuda.so" "$OUT" > "$OUT/check.txt" 2>&1 || rc=$?
echo "check exit=$rc" >> "$OUT/check.txt"
exit "$rc"
