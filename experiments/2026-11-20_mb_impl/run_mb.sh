#!/bin/bash
# M-B 冒烟(docs/MULTI_MODULE_FORCE_DESIGN.md §5 第 1–4 步, §4 A1–A6; 用户 2026-11-20 "写")。分两段:
#   run_mb.sh build        在 181 上(只有 181 有 cmake; 用户 2026-11-20 同意"181 只用 CPU 编译", -j8, 不碰 GPU)
#   run_mb.sh test <stamp> 在 fulda 上(今天 GPU 用 fulda)
#   1. 构建 abi_probe 与插件(sm_75 Kokkos, 同 experiments/2026-11-10_neighbor_pairs/run_np.sh)到 build/mb-<stamp>/
#   2. 基线: 旧构建 np-20261110T155946 在本机跑现有测试(test_neighbor_pairs / test_abi_module / test_molink_serialization /
#      smoke_molinkforce.py), 输出 old_*.txt
#   3. 新构建: test_multi_module_cuda(新) + 同一批现有测试, 输出 new_*.txt; 与基线比 PASS / FAIL 个数与全文(去掉耗时行)
#   4. openmm-ES tests/molink 全套用新构建(只读 openmm-ES; 不写 __pycache__、不用 pytest 缓存)
# GPU 部分等 GPU 空闲(最多 30 分钟)。不可续跑(短, 从头重跑)。输出 runs/<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
ES=/home/ruigengji/openmm-ES
GPU="${MB_GPU:-0}"
JOBS="${MB_JOBS:-8}"
OLD="$SNAP/build/np-20261110T155946"
ESMOD=/home/ruigengji/openmm-ES/experiments/2026-11-03_molink_abi_align/libost_torsion_umbrella.so
DHFR="$SNAP/benchmarks/systems/dhfr_explicit"
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]]
}
wait_gpu_idle() {
    local i
    for i in $(seq 1 60); do check_gpu_idle && return 0; sleep 30; done
    echo "ABORT: GPU $GPU busy for 30 min" >&2; return 1
}
set +u; source "$SNAP/env.sh"; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
MODE="${1:?build | test <stamp>}"
if [[ "$MODE" == build ]]; then
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
B="$SNAP/build/mb-$STAMP"
trap 'rc=$?; printf "build exit=%s\n" "$rc" > "$OUT/build_exit.txt"' EXIT
{ date -Is; hostname; uptime; echo "build=$B"; } > "$OUT/build.txt"

cmake -S "$ROOT/sdk/examples/abi_probe" -B "$B/abi_probe" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/probe_configure.log" 2>&1
cmake --build "$B/abi_probe" --parallel "$JOBS" > "$OUT/probe_build.log" 2>&1
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_PYTHON=ON \
    -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target _molinkforce test_multi_module_cuda test_neighbor_pairs_cuda \
    test_abi_module_cuda test_molink_serialization_cuda > "$OUT/cuda_build.log" 2>&1
echo "[$(date -Is)] built" >> "$OUT/build.txt"
echo "$STAMP"
exit 0
fi
STAMP="${2:?stamp}"
OUT="$HERE/runs/$STAMP"
B="$SNAP/build/mb-$STAMP"
[[ -f "$OUT/build_exit.txt" ]] && grep -q "build exit=0" "$OUT/build_exit.txt" || { echo "build $STAMP not finished" >&2; exit 1; }
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; echo "build=$B"; echo "old=$OLD";
  nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

run_test() {  # build prefix test
    local rc=0 build="$1" pre="$2" t="$3"
    (cd "$build/cuda" && OPENMM_KOKKOS_PLUGIN_DIR="$build/cuda/plugins" MOLINK_ABI_PROBE_LIB="$build/abi_probe/libmolink_abi_probe_cuda.so" \
        "./$t") > "$OUT/${pre}_$t.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/${pre}_$t.txt"
}
run_smoke() {  # build prefix
    local rc=0 build="$1" pre="$2"
    (cd "$build/cuda" && PYTHONPATH="$build/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$build/cuda/plugins" \
        python "$SNAP/python/smoke_molinkforce.py" "$DHFR") > "$OUT/${pre}_smoke_molinkforce.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/${pre}_smoke_molinkforce.txt"
}
wait_gpu_idle
echo "[$(date -Is)] gpu idle, testing" >> "$OUT/run.txt"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export MOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so"
export MOLINK_ABI_MODULE_LIB="$ESMOD"
TESTS=(test_neighbor_pairs_cuda test_abi_module_cuda test_molink_serialization_cuda)
for t in "${TESTS[@]}"; do run_test "$OLD" old "$t"; done
run_smoke "$OLD" old
echo "[$(date -Is)] baseline done" >> "$OUT/run.txt"
run_test "$B" new test_multi_module_cuda
for t in "${TESTS[@]}"; do run_test "$B" new "$t"; done
run_smoke "$B" new
echo "[$(date -Is)] new done" >> "$OUT/run.txt"

rc=0
(cd "$ES" && PYTHONDONTWRITEBYTECODE=1 OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
    PYTHONPATH="$B/cuda/python:$ES/src" python -m pytest -q -p no:cacheprovider tests/molink) > "$OUT/new_openmm_es_tests_molink.txt" 2>&1 || rc=$?
printf 'test exit=%s\n' "$rc" >> "$OUT/new_openmm_es_tests_molink.txt"
echo "[$(date -Is)] openmm-ES tests/molink done" >> "$OUT/run.txt"

{
  f=new_test_multi_module_cuda.txt
  echo "test_multi_module_cuda: $(grep -c '\[PASS\]' "$OUT/$f") PASS, $(grep -c '\[FAIL\]' "$OUT/$f" || true) FAIL, $(tail -n 1 "$OUT/$f")"
  for t in "${TESTS[@]}" smoke_molinkforce; do
    o="$OUT/old_$t.txt"; n="$OUT/new_$t.txt"
    same="DIFFERENT"
    if diff <(grep -v -i -E 'ms/step|seconds|elapsed| s\)' "$o") <(grep -v -i -E 'ms/step|seconds|elapsed| s\)' "$n") > "$OUT/diff_$t.txt"; then
      same="identical text"
    fi
    echo "$t: new $(grep -c '\[PASS\]' "$n") PASS, $(grep -c '\[FAIL\]' "$n" || true) FAIL | old $(grep -c '\[PASS\]' "$o") PASS, $(grep -c '\[FAIL\]' "$o" || true) FAIL | $same"
  done
  echo "openmm-ES tests/molink: $(tail -n 2 "$OUT/new_openmm_es_tests_molink.txt" | tr '\n' ' ')"
} > "$OUT/summary.txt"
echo "[$(date -Is)] done" >> "$OUT/run.txt"
