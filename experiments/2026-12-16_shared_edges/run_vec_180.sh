#!/bin/bash
# §10 跨模块梯度传播(180;冒烟,不可续跑):jaxc 编 v_shared / big/v_shared(sm_75;x_compact 等已编好),再跑 vcheck.py。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT="$H/vec_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; md5sum "$H/vcheck.py" "$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" \
  "$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so"; } > "$OUT/run.txt"
for d in v_shared big/v_shared big/x_compact; do
  if [[ ! -f "$H/$d/model.pjrt" || "$H/$d/model.mlir" -nt "$H/$d/model.pjrt" ]]; then
    "$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc" "$PJRT" "$H/$d/model.mlir" "$H/$d/compile_options.pb" \
      "$H/$d/model.pjrt" > "$H/$d/jaxc.log" 2>&1
  fi
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" "$H/$d/meta.json"
done
export PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
  PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
  JAX_LIB="$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" EB_LIB="$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so"
rc=0
for c in "cubic x_compact v_shared x_compact/cpu_ref_cubic.npz 9000" "big big/x_compact big/v_shared big/x_compact/cpu_ref_big.npz 72000"; do
  read -r sys xd vd ref e <<< "$c"
  LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" "$ENV/bin/python" "$H/vcheck.py" "$sys" \
    "$H/$xd" "$H/$vd" "$H/$ref" "$e" 0.5 "$OUT/vcheck_$sys.json" > "$OUT/vcheck_$sys.txt" 2> "$OUT/vcheck_$sys.err" || rc=1
done
echo "$OUT"
exit "$rc"
