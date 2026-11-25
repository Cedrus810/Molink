#!/bin/bash
# 任务 7 冒烟(180):OpenMM 8.6.1(openmm_8.6_dev,NFS,只读)+ 插件 build/mb86-*,跑 pair_mlp 单点与 500 步闭环;
# PJRT 插件仍用 openmm_dev 的 xla_cuda12(只 dlopen)。参照 B 段用 180 本地 openmm_dev 副本(有 CPU jax)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
E86=/home/ruigengji/miniforge3/envs/openmm_8.6_dev
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$(ls -d $ROOT/projects/openmm-kokkos/build/mb86-* | tail -1)/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT="$HERE/run_pair86_180"; rm -rf "$OUT"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; echo "build=$B"; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$E86/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
  LD_PRELOAD="$SHIM" "$E86/bin/python" "$HERE/smoke86.py" "$HERE/pair_mlp_gpu.py" "$HERE/pair_cubic" "$HERE/build/libmolink_jax_mlp.so" \
  "$OUT/gpu.npz" > "$OUT/gpu.txt" 2> "$OUT/gpu.err"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT" "$ENV/bin/python" "$HERE/pair_mlp_ref.py" "$OUT/gpu.npz" "$HERE/pair_mlp.json" > "$OUT/ref.txt" 2> "$OUT/ref.err"
"$ENV/bin/python" - "$OUT/gpu.npz" "$HERE/run_pair_180/gpu.npz" > "$OUT/vs_852.txt" <<'PY'
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for t in ("cubic", "md"):
    print(f"{t}: 8.6.1 vs 8.5.2 single point |dE| {abs(float(a[t+'/E0']) - float(b[t+'/E0'])):.3g}, "
          f"max|dF| {float(np.abs(a[t+'/F0'] - b[t+'/F0']).max()):.3g}, positions equal {bool(np.array_equal(a[t+'/x0'], b[t+'/x0']))}")
PY
