#!/usr/bin/env bash
# fulda RTX 5090:H2 策略 v3 -> v4 后两份登记重新准入 + 运行前核对(readmit.py),同 readmit_v3。
# 用户 2026-12-16:"v4 跑"。环境只读使用;旧登记备份在 registry_v3_20261216。结束写 exit_v4.txt。
set -uo pipefail
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; H="$(dirname "$F")"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
ENVD=/home/ruigengji/miniforge3/envs/openmm_dpa4c
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
cd "$F"; rm -f exit_v4.txt
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$F/exit_v4.txt"' EXIT
# 等 GPU 上没有别的计算进程(别的窗口在计时,同时跑会干扰它)
while true; do o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader); [[ -z "$o" ]] && break; echo "[$(date -Is)] GPU busy: $o" >> readmit_v4_wait.txt; sleep 30; done
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > readmit_v4.txt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1
MP=$ROOT/molink/forces/manifests/jax_mlp.yaml; MD=$ROOT/molink/forces/manifests/dpa4_deepmd.yaml
PYTHONPATH="$B/python:$ROOT:$ROOT/physics/hamiltonianir/src:$H" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" \
  OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$SHIM" timeout 1800 "$ENV/bin/python" "$H/readmit.py" instance_pair.json $MP \
  > readmit_v4_pair.log 2> readmit_v4_pair.err; echo "pair rc=$?" >> readmit_v4.txt
PYTHONPATH="$ROOT:$ROOT/physics/hamiltonianir/src:/home/ruigengji/OpenMMML-DPA4C/build/python:$H" \
  timeout 2400 "$ENVD/bin/python" "$H/readmit.py" instance_dpa4.json $MD > readmit_v4_dpa4.log 2> readmit_v4_dpa4.err
echo "dpa4 rc=$?" >> readmit_v4.txt
{ date -Is; uptime; } >> readmit_v4.txt
