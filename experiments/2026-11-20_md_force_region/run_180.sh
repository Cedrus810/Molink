#!/bin/bash
# M-D 第一段第 1、2 步冒烟,在 180 上跑(用户 2026-11-20:"180 测试就完了")。Python 用 180 本地的 openmm_dev 副本
# (OpenMM 8.5.2 36a30cb,同 NFS openmm_dev;只读使用),避开 NFS 导入慢。正确性,不计时。不可续跑(短)。
#   1. compiler/kernelcraft/tests/md/test_force_region.py(KERNELCRAFT ABI 11 库 build/kernelcraft-abi11/sm_75)
#   2. openmm_seam.py:DHFR + 8 distance + 8 contact,KERNELCRAFT 模块 vs OpenMM Custom*Force(插件 build/mb-20261120T163052)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
PY=$ENV/bin/python
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="${OUTROOT:-$HERE/runs_180}/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"  # OUTROOT:fulda 上用 runs_fulda180(180 的 /home/canna 挂到 fulda,用户 2026-11-20)
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "python=$PY"; } > "$OUT/run.txt"
cd "$ROOT"
rc=0; KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi11" "$PY" -m pytest -q -p no:cacheprovider \
    compiler/kernelcraft/tests/md/test_force_region.py > "$OUT/test_force_region.txt" 2>&1 || rc=$?
echo "test exit=$rc" >> "$OUT/test_force_region.txt"
echo "[$(date -Is)] test_force_region done (rc=$rc)" >> "$OUT/run.txt"
rc=0; PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
    "$PY" "$HERE/openmm_seam.py" --out "$OUT/seam" --nd "${ND:-8}" --nc "${NC:-8}" \
    --module "$ROOT/build/kc_module-dev/libkernelcraft_module.so" > "$OUT/seam_console.log" 2>&1 || rc=$?
echo "[$(date -Is)] seam done (rc=$rc)" >> "$OUT/run.txt"
