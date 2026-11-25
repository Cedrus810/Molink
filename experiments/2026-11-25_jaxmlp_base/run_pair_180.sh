#!/bin/bash
# 任务 2 第 5 步(180,2080 Ti;冒烟,不可续跑):jaxc 编 pair_cubic,补写 arch,A 段 GPU(shim 开),B 段 CPU 参照与判据。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
JAXC="$HERE/build/jax_probe/jaxc"
NEW="$HERE/build/libmolink_jax_mlp.so"
M="$HERE/pair_cubic"
OUT="$HERE/run_pair_180"; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
if [[ ! -f "$M/model.pjrt" || "$M/model.mlir" -nt "$M/model.pjrt" ]]; then
  s=$(date +%s); "$JAXC" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" > "$M/jaxc.log" 2>&1
  echo "jaxc pair_cubic: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
fi
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
"$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json" "$ARCH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
  LD_PRELOAD="$SHIM" "$ENV/bin/python" "$HERE/pair_mlp_gpu.py" "$M" "$NEW" "$OUT/gpu.npz" > "$OUT/gpu.txt" 2> "$OUT/gpu.err"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT" "$ENV/bin/python" "$HERE/pair_mlp_ref.py" "$OUT/gpu.npz" "$HERE/pair_mlp.json" > "$OUT/ref.txt" 2> "$OUT/ref.err"
