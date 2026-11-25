#!/bin/bash
# 任务 5 第 5 步(180,2080 Ti;冒烟,可重跑:先清输出目录):经 `molink run` + jax_mlp builder 跑 pair_mlp(一次 400 步;200 + 续到 400)
# 与 DPA4 压实版(一次 400 步)。driver 用 11-19 的 water306_driver(306 原子水,Verlet 0.5 fs,CUDA mixed,不含 NonbondedForce
# -> builder 自动加零参数 NonbondedForce)。shim 开。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
DRV="$ROOT/experiments/2026-11-19_dpa4_molink_run"
OUT="$HERE/run_molink_180"; rm -rf "$OUT"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
for m in pair_cubic new_cubic_c2; do
  printf '{"model_dir": "%s", "module": "%s", "pjrt_plugin": "%s", "periodic": true, "force_group": 1}\n' \
      "$HERE/$m" "$HERE/build/libmolink_jax_mlp.so" "$PJRT" > "$OUT/instance_$m.json"
done
export PYTHONPATH="$ROOT:$B/python:$DRV" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD="$SHIM"
run() { "$ENV/bin/python" -m molink.cli run --manifest "$ROOT/molink/forces/manifests/jax_mlp.yaml" --driver water306_driver:build "$@"; }
rc=0
run --instance "$OUT/instance_pair_cubic.json" --total-steps 400 --out "$OUT/pair_once" > "$OUT/pair_once.log" 2>&1 || rc=1
run --instance "$OUT/instance_pair_cubic.json" --total-steps 200 --out "$OUT/pair_split" > "$OUT/pair_split1.log" 2>&1 || rc=1
run --instance "$OUT/instance_pair_cubic.json" --total-steps 400 --out "$OUT/pair_split" --resume > "$OUT/pair_split2.log" 2>&1 || rc=1
run --instance "$OUT/instance_new_cubic_c2.json" --total-steps 400 --out "$OUT/dpa4_once" > "$OUT/dpa4_once.log" 2>&1 || rc=1
exit $rc
