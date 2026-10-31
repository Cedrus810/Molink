#!/usr/bin/env bash
# Explicit execution only, after the node is available. No production installs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
# Kokkos installs and historical results were copied into the snapshot on 2026-11-01
# (projects/README.md); read them from there so the frozen /home/ruigengji/openmm_kokkos is not needed.
ORIGINAL="$SNAP"
MODE="${1:---help}"
case "$MODE" in
    host|cuda) ;;
    --help|-h)
        echo "Usage: bash $0 host|cuda"
        echo "Run only after the node is available. No action is taken without a mode."
        echo "Each invocation creates fresh results under $HERE/runs and builds under $SNAP/build."
        echo "M2_JOBS defaults to 2; M2_GPU defaults to device 0 (CUDA mode only)."
        exit 0 ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || { echo "Expected one mode" >&2; exit 2; }
JOBS="${M2_JOBS:-2}"
GPU="${M2_GPU:-0}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ && "$GPU" =~ ^[0-9]+$ ]] || {
    echo "M2_JOBS must be positive; M2_GPU must be a physical GPU index" >&2; exit 2;
}
[[ "${LD_PRELOAD:-}" != *primary_ctx_shim* ]] || {
    echo "ABORT: run the unshimmed M2 baseline; record shim validation separately" >&2; exit 1;
}
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]] || {
        echo "ABORT: GPU $GPU is busy" >&2; return 1;
    }
}
if [[ "$MODE" == cuda ]]; then
    check_gpu_idle
fi

# Activation hooks reference unset variables; restore -u after activation.
set +u
source "$SNAP/env.sh"
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
unset OPENMM_KOKKOS_PLUGIN_DIR
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
PYTHON="$(command -v python3)"
mkdir -p "$HERE/runs"
OUT="$(mktemp -d "$HERE/runs/${MODE}.XXXXXXXX")"
BUILD_DIR="$SNAP/build/m2-$(basename "$OUT")"
echo "Results: $OUT"
echo "Build: $BUILD_DIR"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{
    date -Is
    hostname
    printf 'mode=%s\nsource=%s\nbuild=%s\ncompiler=%s\nOpenMM=%s\njobs=%s\nLD_PRELOAD=%s\n' \
        "$MODE" "$SNAP" "$BUILD_DIR" "$COMPILER" "$OPENMM_DIR" "$JOBS" "${LD_PRELOAD:-}"
} > "$OUT/run.txt"

run_test() {
    local name="$1" rc=0
    (cd "$BUILD_DIR" && "./$name") > "$OUT/$name.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$name.txt"
    return "$rc"
}
if [[ "$MODE" == host ]]; then
    KOKKOS="${KOKKOS_HOST_DIR:-$ORIGINAL/third_party/kokkos-install-host}"
    printf 'Kokkos=%s\n' "$KOKKOS" >> "$OUT/run.txt"
    cmake -S "$SNAP" -B "$BUILD_DIR" -G "Unix Makefiles" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$COMPILER" \
        -DOPENMM_DIR="$OPENMM_DIR" -DKOKKOS_HOST_DIR="$KOKKOS" > "$OUT/configure.log" 2>&1
    cmake --build "$BUILD_DIR" --parallel "$JOBS" \
        --target test_kokkos_force test_plugin_load > "$OUT/build.log" 2>&1
    run_test test_kokkos_force
    run_test test_plugin_load
    # Historical Reference evidence is read-only. The frozen host tree lacks
    # test_plugin_load: do not manufacture a pre-merge plugin-load baseline.
    "$PYTHON" "$HERE/compare_logs.py" \
        "$ORIGINAL/results/P1-4/test_kokkos_force_reference_kasuga01.txt" \
        "$OUT/test_kokkos_force.txt" --test test_kokkos_force > "$OUT/comparison.txt"
    echo "Historical plugin-load baseline unavailable; current protocol test only." >> "$OUT/comparison.txt"
else
    KOKKOS="${KOKKOS_CUDA_DIR:-$ORIGINAL/third_party/kokkos-install-cuda-sm75}"
    printf 'Kokkos=%s\nGPU=%s\n' "$KOKKOS" "$GPU" >> "$OUT/run.txt"
    nvidia-smi -i "$GPU" > "$OUT/gpu_before.txt"
    cmake -S "$SNAP/cuda-plugin" -B "$BUILD_DIR" -G "Unix Makefiles" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$COMPILER" \
        -DOPENMM_DIR="$OPENMM_DIR" -DKOKKOS_CUDA_DIR="$KOKKOS" > "$OUT/configure.log" 2>&1
    cmake --build "$BUILD_DIR" --parallel "$JOBS" \
        --target test_kokkos_force_cuda > "$OUT/build.log" 2>&1
    check_gpu_idle
    # Pin the same physical device checked by nvidia-smi, regardless of CUDA's
    # index ordering or an inherited CUDA_VISIBLE_DEVICES setting.
    GPU_UUID="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
    [[ "$GPU_UUID" == GPU-* ]] || { echo "ABORT: invalid GPU UUID" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="$GPU_UUID"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES" >> "$OUT/run.txt"
    export OPENMM_KOKKOS_PLUGIN_DIR="$BUILD_DIR/plugins"
    run_test test_kokkos_force_cuda
    "$PYTHON" "$HERE/compare_logs.py" \
        "$ROOT/experiments/2026-10-29_M1_kokkos_snapshot/test_kokkos_force_cuda.txt" \
        "$OUT/test_kokkos_force_cuda.txt" --test test_kokkos_force_cuda --expected 83 > "$OUT/comparison.txt"
fi
cat "$OUT/comparison.txt"
