#!/bin/bash
# fulda 5090(sm_120)冒烟:12-16 四个新功能端到端(用户 2026-12-16:"跑")。openmm_dev(180 副本)只读,不可续跑。
# ① 入口 kernelcraft_region:check.py + molink run 1000 + 续跑到 2000;② 本地 MetaD:check_metad + 连续 3000 vs 1500+续跑;
# ③ com_distance 对 CustomCentroidBondForce;④ gyration 对 CustomCVForce(经入口)。
set -eo pipefail
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$ROOT/experiments/2026-12-16_fulda_check/fulda_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15 JAX_PLATFORMS=cpu
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
MOD=$ROOT/build/kc_module-abi15/libkernelcraft_module.so
M=$ROOT/molink/forces/manifests/kernelcraft_region.yaml
PY="$ENV/bin/python"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
# ① 入口
E=$ROOT/experiments/2026-12-16_kc_molink_entry; mkdir -p "$OUT/entry"; cd "$E"
export PYTHONPATH="$B/cuda/python:$ROOT:$E"
"$PY" make_inputs.py "$MOD" > "$OUT/entry/make_inputs.log" 2>&1
"$PY" check.py instance.json > "$OUT/entry/check.log" 2>&1 || echo "rc=$?" >> "$OUT/entry/check.log"
"$PY" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build --out "$OUT/entry/run" --total-steps 1000 > "$OUT/entry/run1.log" 2>&1 || echo "rc=$?" >> "$OUT/entry/run1.log"
"$PY" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build --out "$OUT/entry/run" --total-steps 2000 > "$OUT/entry/run2.log" 2>&1 || echo "rc=$?" >> "$OUT/entry/run2.log"
# ② 本地 MetaD
L=$ROOT/experiments/2026-12-16_kc_local_metad; mkdir -p "$OUT/metad/check"; cd "$L"
export PYTHONPATH="$B/cuda/python:$ROOT:$L"
"$PY" make_inputs.py "$MOD" > "$OUT/metad/make_inputs.log" 2>&1
"$PY" check_metad.py instance.json "$OUT/metad/check" > "$OUT/metad/check.log" 2>&1 || echo "rc=$?" >> "$OUT/metad/check.log"
R=("$PY" -m molink.cli run --manifest "$M" --instance instance.json --driver driver:build)
"${R[@]}" --out "$OUT/metad/run_a" --total-steps 3000 > "$OUT/metad/run_a.log" 2>&1 || echo "rc=$?" >> "$OUT/metad/run_a.log"
"${R[@]}" --out "$OUT/metad/run_b" --total-steps 1500 > "$OUT/metad/run_b1.log" 2>&1 || echo "rc=$?" >> "$OUT/metad/run_b1.log"
"${R[@]}" --out "$OUT/metad/run_b" --total-steps 3000 > "$OUT/metad/run_b2.log" 2>&1 || echo "rc=$?" >> "$OUT/metad/run_b2.log"
"$PY" compare_resume.py "$OUT/metad/run_a" "$OUT/metad/run_b" > "$OUT/metad/compare.log" 2>&1 || echo "rc=$?" >> "$OUT/metad/compare.log"
# ③ ④ 真 OpenMM 对拍
T=$ROOT/experiments/2026-12-15_kc_table_bias; cd "$T"
export PYTHONPATH="$B/cuda/python:$ROOT"
"$PY" module_check_com.py --out "$OUT/com" --module "$MOD" --molink-build "$B/cuda" > "$OUT/com.log" 2>&1 || echo "rc=$?" >> "$OUT/com.log"
"$PY" module_check_gyr.py --out "$OUT/gyr" --module "$MOD" --molink-build "$B/cuda" > "$OUT/gyr.log" 2>&1 || echo "rc=$?" >> "$OUT/gyr.log"
{ date -Is; uptime; } >> "$OUT/run.txt"; echo done > "$OUT/done.txt"
