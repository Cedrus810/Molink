#!/bin/bash
# shim 加 cuCtxCreate_v4 后的核对(180):OpenMM 8.6.1 与 8.5.2 各用旧 / 新 shim 跑 pair_mlp A 段(单点 + 500 步闭环,计循环时间),
# 新 shim 时再跑参照 B 段;看 "shim not active" 提示与 shim 的接管日志。冒烟,不可续跑。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
E86=/home/ruigengji/miniforge3/envs/openmm_8.6_dev
ENV=/home/canna/miniforge3/envs/openmm_dev
B86="$(ls -d $ROOT/projects/openmm-kokkos/build/mb86-* | tail -1)/cuda"
B85="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda"
OLD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
NEW="$HERE/build/shim/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT="$HERE/run_shim_180"; rm -rf "$OUT"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1 MOLINK_PJRT_PLUGIN="$PJRT"
export OPENMM_PRIMARY_CTX_SHIM_VERBOSE=1
for v in 86 85; do
  for s in old new; do
    shim=$([[ $s == old ]] && echo "$OLD" || echo "$NEW")
    if [[ $v == 86 ]]; then
      PYTHONPATH="$B86/python" OPENMM_KOKKOS_PLUGIN_DIR="$B86/plugins" OPENMM_PLUGIN_DIR="$E86/lib/plugins" LD_PRELOAD="$shim" \
        "$E86/bin/python" "$HERE/smoke86.py" "$HERE/pair_mlp_gpu.py" "$HERE/pair_cubic" "$HERE/build/libmolink_jax_mlp.so" \
        "$OUT/gpu_${v}_$s.npz" > "$OUT/gpu_${v}_$s.txt" 2> "$OUT/gpu_${v}_$s.err"
    else
      PYTHONPATH="$B85/python" OPENMM_KOKKOS_PLUGIN_DIR="$B85/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$shim" \
        "$ENV/bin/python" "$HERE/pair_mlp_gpu.py" "$HERE/pair_cubic" "$HERE/build/libmolink_jax_mlp.so" \
        "$OUT/gpu_${v}_$s.npz" > "$OUT/gpu_${v}_$s.txt" 2> "$OUT/gpu_${v}_$s.err"
    fi
    echo "$v $s: $(grep 'loop wall' "$OUT/gpu_${v}_$s.txt"); 'shim not active' lines: $(grep -c 'shim not active' "$OUT/gpu_${v}_$s.err" || true); takeover lines: $(grep -c 'primary_ctx_shim\] cuCtxCreate' "$OUT/gpu_${v}_$s.err" || true) ($(grep -o 'cuCtxCreate_v[24]' "$OUT/gpu_${v}_$s.err" | sort -u | tr '\n' ' '))" >> "$OUT/summary.txt"
  done
  JAX_PLATFORMS=cpu PYTHONPATH="$ROOT" "$ENV/bin/python" "$HERE/pair_mlp_ref.py" "$OUT/gpu_${v}_new.npz" "$HERE/pair_mlp.json" > "$OUT/ref_${v}_new.txt" 2>&1 || true
  echo "$v new reference check: $(grep failures "$OUT/ref_${v}_new.txt")" >> "$OUT/summary.txt"
done
