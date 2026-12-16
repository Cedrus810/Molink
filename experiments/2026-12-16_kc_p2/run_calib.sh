#!/bin/bash
# P2.4:本机自动标定 + cost model 选择对实测(calib_check.py)。openmm_8.6_dev 只读使用(KERNELCRAFT 只要 numpy + ctypes);
# 标定缓存写 build/kernelcraft-calib/(按设备身份分文件)。用法:run_calib.sh <tag>。冒烟,不可续跑。
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
if [[ $1 == fulda ]]; then PY=/home/canna/miniforge3/envs/openmm_dev/bin/python; else PY=/home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python; fi
OUT="$H/calib_$1_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; md5sum "$H/calib_check.py"; } > "$OUT/run.txt"
"$PY" "$H/calib_check.py" "$OUT/calib_check.json" > "$OUT/calib_check.log" 2>&1 || echo "rc=$?" >> "$OUT/calib_check.log"
echo "$OUT"
