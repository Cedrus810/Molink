#!/bin/bash
# 任务 3 第 3 步(180,2080 Ti;冒烟,不可续跑):jaxc 编 new_cubic_c2 / new_cubic_c2bad,补写 arch,跑 compact_check.py(shim 开)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
JAXC="$HERE/build/jax_probe/jaxc"
NEW="$HERE/build/libmolink_jax_mlp.so"
OUT="$HERE/run_c2_180"; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
for d in new_cubic_c2 new_cubic_c2bad; do
  if [[ ! -f "$HERE/$d/model.pjrt" || "$HERE/$d/model.mlir" -nt "$HERE/$d/model.pjrt" ]]; then
    s=$(date +%s); "$JAXC" "$PJRT" "$HERE/$d/model.mlir" "$HERE/$d/compile_options.pb" "$HERE/$d/model.pjrt" > "$HERE/$d/jaxc.log" 2>&1
    echo "jaxc $d: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
  fi
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$HERE/$d/meta.json" "$ARCH"
done
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$HERE/compact_check.py" "$HERE" "$NEW" > "$OUT/check.txt" 2> "$OUT/check.err"
