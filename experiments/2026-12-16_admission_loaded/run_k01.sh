#!/bin/bash
# kasuga01 冒烟:P1.4 加载身份与拦截。① jax_mlp(check_jax.py);② KERNELCRAFT:正确构建 run.json 记录,旧 ABI 13 构建被拦。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
( cd /home/ruigengji/molink/experiments/2026-12-07_h2_force_admission && source env.sh && export PYTHONPATH="$PYTHONPATH:$(pwd)" \
  && $PY "$HERE/check_jax.py" "$OUT/jax" > "$OUT/jax.log" 2> "$OUT/jax.err" ) || echo "rc=$?" >> "$OUT/jax.log"
ROOT=/home/ruigengji/molink; ENV=/home/ruigengji/miniforge3/envs/openmm_dev; B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
E=$ROOT/experiments/2026-12-16_kc_molink_entry
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15 JAX_PLATFORMS=cpu
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT:$E"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
M=$ROOT/molink/forces/manifests/kernelcraft_region.yaml
cd "$E"
"$ENV/bin/python" make_inputs.py "$ROOT/build/kc_module-abi15/libkernelcraft_module.so" > /dev/null
"$ENV/bin/python" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build --out "$OUT/kc_ok" \
  --total-steps 200 > "$OUT/kc_ok.log" 2>&1 || echo "rc=$?" >> "$OUT/kc_ok.log"
"$ENV/bin/python" -c "import json,sys; i=json.load(open('instance.json')); i['module']='$ROOT/build/kc_module-abi13/libkernelcraft_module.so'; json.dump(i, open('$OUT/instance_abi13.json','w'), indent=1)"
"$ENV/bin/python" -m molink.cli run --manifest "$M" --instance "$OUT/instance_abi13.json" --driver driver:build --out "$OUT/kc_abi13" \
  --total-steps 200 > "$OUT/kc_abi13.log" 2>&1 || echo "rc=$?" >> "$OUT/kc_abi13.log"
echo "$OUT"
