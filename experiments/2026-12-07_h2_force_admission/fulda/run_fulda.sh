#!/usr/bin/env bash
# H2（ADR-008）在 fulda RTX 5090 上：pair_mlp（jax_mlp，sm_120 重新 jaxc）和 DPA4（DeepmdForce，sm_120 .pt2）
# 各做一次校准测量（calibrate.py）+ 准入/登记 + `molink run` 200 步 + 改实例拒跑（admit_case.py），登记在 fulda/registry。
# 用户 2026-12-07："fulda 跑一下啊？"。可续跑：已有输出的步骤跳过。结束写 exit.txt。环境只读使用。
set -uo pipefail
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; H="$(dirname "$F")"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev          # 180 的 openmm_dev 副本（fulda 挂载）
ENVD=/home/ruigengji/miniforge3/envs/openmm_dpa4c
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
JAXC=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc   # conda 编译器编（fulda 无 AVX-512）
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
cd "$F"; rm -f exit.txt
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$F/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$F/run.txt"; }
while true; do o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader); [[ -z "$o" ]] && break; step "GPU busy: $o"; sleep 30; done
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } >> run.txt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1
M=$F/models/pair
if [[ ! -f $M/model.pjrt ]]; then
  step "jaxc pair"; "$JAXC" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" > "$M/jaxc.log" 2>&1; rc=$?; step "jaxc rc=$rc"; [[ $rc -eq 0 ]] || exit $rc
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_120'; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json"
fi
pair() { PYTHONPATH="$B/python:$ROOT:$ROOT/physics/hamiltonianir/src:$H" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" \
  OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$SHIM" timeout 1800 "$ENV/bin/python" "$@"; }
dpa4() { PYTHONPATH="$ROOT:$ROOT/physics/hamiltonianir/src:/home/ruigengji/OpenMMML-DPA4C/build/python:$H" \
  timeout 2400 "$ENVD/bin/python" "$@"; }
MP=$ROOT/molink/forces/manifests/jax_mlp.yaml; MD=$ROOT/molink/forces/manifests/dpa4_deepmd.yaml
[[ -f calib_pair.json ]] || { step "calibrate pair"; pair "$H/calibrate.py" instance_pair.json $MP calib_pair.json > calib_pair.log 2> calib_pair.err; step "rc=$?"; }
[[ -f admission_report_pair.json ]] || { step "admit pair"; pair "$H/admit_case.py" pair instance_pair.json $MP pjrt_plugin "\"$ENV/lib/python3.12/site-packages/openmm/__init__.py\"" > admit_pair.log 2> admit_pair.err; step "rc=$?"; }
[[ -f calib_dpa4.json ]] || { step "calibrate dpa4"; dpa4 "$H/calibrate.py" instance_dpa4.json $MD calib_dpa4.json > calib_dpa4.log 2> calib_dpa4.err; step "rc=$?"; }
[[ -f admission_report_dpa4.json ]] || { step "admit dpa4"; dpa4 "$H/admit_case.py" dpa4 instance_dpa4.json $MD charge 1 > admit_dpa4.log 2> admit_dpa4.err; step "rc=$?"; }
step done
