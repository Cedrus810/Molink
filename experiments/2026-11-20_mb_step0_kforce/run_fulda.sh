#!/bin/bash
# M-B step 0 (docs/MULTI_MODULE_FORCE_DESIGN.md §5; user 2026-11-20 "直接去 fulda测去"): kforce_perf.py, 10 rounds x 2000 steps,
# warmup 500. Build np-20261110T155946 (used on fulda 2026-11-19; no rebuild). Waits for an idle GPU (up to 30 min).
# Not resumable (short; rerun from scratch). Output: runs/<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="${NP_BUILD:-/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946}"
GPU="${NP_GPU:-0}"
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]]
}
set +u; source /home/ruigengji/molink/projects/openmm-kokkos/env.sh; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$B/cuda/python"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
export MOLINK_ABI_PROBE_LIB="$B/abi_probe/libmolink_abi_probe_cuda.so"
OUT="$HERE/runs/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
for i in $(seq 1 60); do check_gpu_idle && break; sleep 30; done
check_gpu_idle || { echo "ABORT: GPU busy for 30 min" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
{ date -Is; hostname; uptime; nvidia-smi -i "$GPU" --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader;
  echo "build=$B"; } > "$OUT/run.txt"
python "$HERE/kforce_perf.py" --out "$OUT" --rounds 10 --steps 2000 --warmup 500 > "$OUT/console.log" 2>&1
