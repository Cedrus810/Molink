#!/bin/bash
# P4 共享边(180,2080 Ti;冒烟,不可续跑):jaxc 编 x_compact / y_shared / y_small(本卡架构,meta 补写 arch),再跑 check.py、
# bench.py。Python 用 180 本地 openmm_dev 副本(只读);PJRT 插件用 NFS openmm_dev 的(只读,dlopen);插件 build/df-20261216T142058。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-20261216T142058/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
JAXC="$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc"
JAX_LIB="$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so"
EB_LIB="$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so"
OUT="$HERE/run_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader;
  md5sum "$HERE/check.py" "$HERE/bench.py"; } > "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
for d in x_compact y_shared y_small; do
  if [[ ! -f "$HERE/$d/model.pjrt" || "$HERE/$d/model.mlir" -nt "$HERE/$d/model.pjrt" ]]; then
    s=$(date +%s); "$JAXC" "$PJRT" "$HERE/$d/model.mlir" "$HERE/$d/compile_options.pb" "$HERE/$d/model.pjrt" > "$HERE/$d/jaxc.log" 2>&1
    echo "jaxc $d: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
  fi
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" \
      "$HERE/$d/meta.json" "$ARCH"
done
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1 CHECK_OUT="$OUT"
rc=0
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$HERE/check.py" "$B" "$JAX_LIB" "$EB_LIB" "$HERE" > "$OUT/check.txt" 2> "$OUT/check.err" || rc=$?
echo "check exit=$rc" >> "$OUT/check.txt"
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$HERE/bench.py" "$JAX_LIB" "$EB_LIB" "$HERE" 1000 5 "$OUT/bench.json" > "$OUT/bench.txt" 2> "$OUT/bench.err" || true
echo "$OUT"
exit "$rc"
