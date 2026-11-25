#!/bin/bash
# 诊断 3 的启动器(180):逐步找 async / sync 轨迹分叉。用法 run_probe_diverge.sh <kc|geom>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="${B:-/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T124007}"
export B OM_ES_MOLINK_BUILD=$B/cuda KERNELCRAFT_LIB_DIR=/home/ruigengji/molink/build/kernelcraft-abi12
export OPENMM_PLUGIN_DIR=/home/canna/miniforge3/envs/openmm_dev/lib/plugins PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
ls -l /home/ruigengji/openmm-ES/build/molink/libost_geom_bias.so
/home/canna/miniforge3/envs/openmm_dev/bin/python "$HERE/probe_diverge.py" /home/ruigengji/molink/build/kc_module-abi12/libkernelcraft_module.so \
    "$HERE/runs/20261124T124007" "$1"
echo "exit=$?"
