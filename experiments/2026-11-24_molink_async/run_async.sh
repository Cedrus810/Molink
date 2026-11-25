#!/bin/bash
# MOLINKForce 异步执行冒烟(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md §3;用户 2026-11-24"先解决 openmm-es的问题")。分两段:
#   run_async.sh build        181 只用 CPU 编译(-j8),插件到 projects/openmm-kokkos/build/async-<stamp>/(同 M-B 的 run_mb.sh build)
#   run_async.sh test <stamp> [tag]  180(2080 Ti;tag=fulda 时在 fulda 5090 上,输出 runs/<stamp>-fulda/):已有 C++ 测试新旧构建对比 + async_real.py(开 / 关 A/B,含计时)
# 冒烟,不可续跑(短,从头重跑)。输出 runs/<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
OLD="$SNAP/build/mb-20261120T163052"
MODE="${1:?build | test <stamp>}"
if [[ "$MODE" == build ]]; then
  set +u; source "$SNAP/env.sh"; set -u
  COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
  STAMP="$(date +%Y%m%dT%H%M%S)"
  OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
  B="$SNAP/build/async-$STAMP"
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
TAG="${3:-}"  # 可选: 另一台机器的输出放 runs/<stamp>-<tag>/(例: fulda)
B="$SNAP/build/async-$STAMP"
grep -q "build exit=0" "$HERE/runs/$STAMP/build_exit.txt" || { echo "build $STAMP not finished" >&2; exit 1; }
OUT="$HERE/runs/$STAMP${TAG:+-$TAG}"; mkdir -p "$OUT"
ENV=/home/canna/miniforge3/envs/openmm_dev
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi12"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "new=$B old=$OLD"; ls -l /home/ruigengji/openmm-ES/build/molink/libost_geom_bias.so; } > "$OUT/run.txt"
run_test() {  # build prefix test
  local rc=0 build="$1" pre="$2" t="$3"
  (cd "$build/cuda" && OPENMM_KOKKOS_PLUGIN_DIR="$build/cuda/plugins" \
      MOLINK_ABI_PROBE_LIB="$build/abi_probe/libmolink_abi_probe_cuda.so" "./$t") > "$OUT/${pre}_$t.txt" 2>&1 || rc=$?
  printf 'test exit=%s\n' "$rc" >> "$OUT/${pre}_$t.txt"
}
for t in test_multi_module_cuda test_neighbor_pairs_cuda test_abi_module_cuda test_molink_serialization_cuda; do
  run_test "$OLD" old "$t"
  run_test "$B" new "$t"
done
for t in test_multi_module_cuda test_neighbor_pairs_cuda test_abi_module_cuda test_molink_serialization_cuda; do
  if diff <(grep -v -i -E 'µs|us/|ms|time|elapsed|took' "$OUT/old_$t.txt") \
          <(grep -v -i -E 'µs|us/|ms|time|elapsed|took' "$OUT/new_$t.txt") > "$OUT/diff_$t.txt"; then
    echo "$t: same as old build" >> "$OUT/cpp_summary.txt"
  else
    echo "$t: DIFFERS (see diff_$t.txt)" >> "$OUT/cpp_summary.txt"
  fi
done
export OM_ES_MOLINK_BUILD="$B/cuda"
"$ENV/bin/python" "$HERE/async_real.py" --out "$OUT" ${ASYNC_ARGS:-} --kc-module "$ROOT/build/kc_module-abi12/libkernelcraft_module.so" \
    > "$OUT/console.log" 2>&1
