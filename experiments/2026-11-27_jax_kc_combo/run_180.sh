#!/bin/bash
# A1–A3(180,2080 Ti;Python 用 180 本地 openmm_dev 副本,只读)。
# 插件 b6-20261127T102558(避开 PBS 33940 在读的 async-20261124T204854);shim 开(8.5.2 用 _v2 路径);
# PJRT 插件用 NFS openmm_dev 的 xla_cuda12(只 dlopen)。K 由 MOLINK_COMBO_BIAS 决定(K2 = 2 distance + 2 contact)。
# 用法(在 180 上):bash run_180.sh [stage]  stage ∈ all|a1|a2|a3
set -euo pipefail
HERE=/home/ruigengji/molink/experiments/2026-11-27_jax_kc_combo
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/b6-20261127T102558/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
KCMOD="$ROOT/build/kc_module-abi12/libkernelcraft_module.so"
BASE="$ROOT/experiments/2026-11-25_jaxmlp_base"
OUT="$HERE/run_180"
STAGE="${1:-all}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT:$B/python:$HERE" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD="$SHIM"
export MOLINK_COMBO_BIAS="$HERE/K2/bias.json" MOLINK_COMBO_KC_MODULE="$KCMOD"
PY="$ENV/bin/python"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/env.txt"
printf '{"model_dir": "%s", "module": "%s", "pjrt_plugin": "%s", "periodic": true, "force_group": 1}\n' \
    "$BASE/pair_cubic" "$BASE/build/libmolink_jax_mlp.so" "$PJRT" > "$OUT/instance.json"
INST="$OUT/instance.json"
run() { local arm="$1" steps="$2" out="$3"; shift 3; MOLINK_COMBO_MODE="$arm" "$PY" -m molink.cli run \
        --manifest "$ROOT/molink/forces/manifests/jax_mlp.yaml" --driver combo_driver:build \
        --instance "$INST" --total-steps "$steps" --out "$out" "$@"; }

if [ "$STAGE" = all ] || [ "$STAGE" = a1 ]; then
  # A1 接线冒烟:四个臂各 200 步;退出码 0;run.json 的 force_indices = [零参数 NonbondedForce, JaxForce]
  for arm in fused unfused native none; do
    run "$arm" 200 "$OUT/a1_$arm" > "$OUT/a1_$arm.log" 2>&1
    "$PY" - "$OUT/a1_$arm/run.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
assert len(m["force_indices"]) == 2, m["force_indices"]
assert m["force_group"] == 1 and m["finished_at_step"] == 200, m
print("A1", sys.argv[1], "force_indices", m["force_indices"], "ms/step", m["ms_per_step"], "OK")
EOF
  done
fi

if [ "$STAGE" = all ] || [ "$STAGE" = a2 ]; then
  # A2 分组正确性(同一次取证里含 A3.1 的改参数):fused/unfused/native/none 各一份 npz
  for arm in fused unfused native none; do
    MOLINK_COMBO_MODE="$arm" "$PY" "$HERE/check_groups.py" --bias "$HERE/K2/bias.json" --mode "$arm" \
        --instance "$INST" --out "$OUT/groups_$arm.npz" > "$OUT/groups_$arm.log" 2>&1
  done
  # 每个臂的 MD 后构型不同,参照必须逐臂算(jax_ref 读各自 npz 的 x_initial/x_md)
  for arm in fused unfused native none; do
    JAX_PLATFORMS=cpu "$PY" "$HERE/jax_ref.py" "$OUT/groups_$arm.npz" "$BASE/pair_mlp.json" "$OUT/jaxref_$arm.npz" > "$OUT/jaxref_$arm.log" 2>&1
  done
  for arm in fused unfused native none; do
    echo "== judge $arm =="
    if [ "$arm" = fused ]; then
      "$PY" "$HERE/judge.py" "$OUT/groups_fused.npz" "$OUT/jaxref_fused.npz" "$OUT/groups_unfused.npz" 2>&1 | tee "$OUT/judge_$arm.log"
    else
      "$PY" "$HERE/judge.py" "$OUT/groups_$arm.npz" "$OUT/jaxref_$arm.npz" 2>&1 | tee "$OUT/judge_$arm.log"
    fi
  done
fi

if [ "$STAGE" = all ] || [ "$STAGE" = a3 ]; then
  # A3.2 确定性基线:同初态同 seed 一次 400 步,跑两遍
  for d in a3_once_a a3_once_b; do rm -rf "$OUT/$d"; run fused 400 "$OUT/$d" > "$OUT/$d.log" 2>&1; done
  "$PY" "$HERE/runcheck.py" csv "$OUT/a3_once_a" "$OUT/a3_once_b" > "$OUT/a3_once_csv.txt" 2>&1 || true
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_once_a" --out "$OUT/rb_once_a.npz" --instance "$INST" > "$OUT/rb_once_a.log" 2>&1
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_once_b" --out "$OUT/rb_once_b.npz" --instance "$INST" > "$OUT/rb_once_b.log" 2>&1
  "$PY" "$HERE/runcheck.py" cmp "$OUT/rb_once_a.npz" "$OUT/rb_once_b.npz" > "$OUT/a3_once_cmp.txt" 2>&1 || true
  # A3.3 续跑:先 200;原始 split 留作"最后一帧"参照;改 k×3 在副本上做,再拷两份各续到 400
  rm -rf "$OUT/a3_split" "$OUT/a3_split_e" "$OUT/a3_split_r1" "$OUT/a3_split_r2"
  run fused 200 "$OUT/a3_split" > "$OUT/a3_split1.log" 2>&1
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_split" --out "$OUT/rb_split.npz" --instance "$INST" > "$OUT/rb_split.log" 2>&1
  cp -r "$OUT/a3_split" "$OUT/a3_split_e"
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_split_e" --out "$OUT/rb_split_e.npz" --instance "$INST" --set-k kd0,3 > "$OUT/rb_split_e.log" 2>&1
  cp -r "$OUT/a3_split_e" "$OUT/a3_split_r1"; cp -r "$OUT/a3_split_e" "$OUT/a3_split_r2"
  run fused 400 "$OUT/a3_split_r1" --resume > "$OUT/a3_split_r1.log" 2>&1
  run fused 400 "$OUT/a3_split_r2" --resume > "$OUT/a3_split_r2.log" 2>&1
  grep -h "resuming" "$OUT/a3_split_r1.log" "$OUT/a3_split_r2.log" > "$OUT/a3_resume_log.txt" || true
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_split_r1" --out "$OUT/rb_split_r1.npz" --instance "$INST" > "$OUT/rb_split_r1.log" 2>&1
  MOLINK_COMBO_MODE=fused "$PY" "$HERE/runcheck.py" readback "$OUT/a3_split_r2" --out "$OUT/rb_split_r2.npz" --instance "$INST" > "$OUT/rb_split_r2.log" 2>&1
  "$PY" "$HERE/runcheck.py" cmp "$OUT/rb_split_r1.npz" "$OUT/rb_split_r2.npz" > "$OUT/a3_split_cmp.txt" 2>&1 || true
  "$PY" "$HERE/runcheck.py" csv "$OUT/a3_split_r1" "$OUT/a3_split_r2" > "$OUT/a3_split_csv.txt" 2>&1 || true
  "$PY" "$HERE/runcheck.py" cmp "$OUT/rb_split.npz" "$OUT/rb_split_r1.npz" > "$OUT/a3_split_vs_once.txt" 2>&1 || true
  # 第 200 步读回 vs split 最后一帧(同一 checkpoint,续跑装载正确性)
  "$PY" "$HERE/runcheck.py" cmp "$OUT/rb_split.npz" "$OUT/rb_split_e.npz" > "$OUT/a3_split_readback200.txt" 2>&1 || true
  # A3.4 能量漂移(只报数)
  for d in a3_once_a a3_split_r1; do
    "$PY" - "$OUT/$d/energies.csv" <<'EOF' >> "$OUT/a3_drift.txt"
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
t = [float(r["total_kJmol"]) for r in rows]
print(sys.argv[1], f"first step {rows[0]['step']} total {t[0]!r} -> last step {rows[-1]['step']} total {t[-1]!r}, drift {t[-1] - t[0]:+.6f}")
EOF
  done
fi
echo "run_180 done: $STAGE"
