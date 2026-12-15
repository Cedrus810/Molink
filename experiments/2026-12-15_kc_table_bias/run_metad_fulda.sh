#!/bin/bash
# 本地 MetaD 整作业计时(fulda 5090):ROUNDS 轮 × 三臂(base kct omm),每轮顺序按固定种子打乱,每次一个全新进程,
# 每次 STEPS 步(每 500 步提交一张表,每 10 段 checkpoint)。run 目录写 fulda 本地盘 LOCAL。可续跑(已有 timing.json 的跳过)。
# 用法:LOCAL=/home/cyanus/molink_rt/kc_metad ./run_metad_fulda.sh [OUTDIR]。openmm_dev(180 副本)只读。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
: "${LOCAL:?}"
ROUNDS=${ROUNDS:-3}; STEPS=${STEPS:-100000}
OUT="${1:-$HERE/metad_fulda_$(date +%Y%m%dT%H%M%S)}"; mkdir -p "$OUT"
LRUN="$LOCAL/$(basename "$OUT")"; mkdir -p "$LRUN"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; echo "ROUNDS=$ROUNDS STEPS=$STEPS LRUN=$LRUN"; } >> "$OUT/run.txt"
COMMON=(--module "$ROOT/build/kc_module-abi15/libkernelcraft_module.so" --molink-build "$B/cuda" --steps "$STEPS")
for r in $(seq 1 "$ROUNDS"); do
  order=$(python3 -c "import random; a=['base','kct','omm']; random.Random(20261215+$r).shuffle(a); print(' '.join(a))")
  echo "round $r: $order" >> "$OUT/order.txt"
  for arm in $order; do
    d="$OUT/r${r}_$arm"
    [ -f "$d/timing.json" ] && continue
    rm -rf "$LRUN/r${r}_$arm"; mkdir -p "$d"
    t0=$(date +%s.%N)
    "$ENV/bin/python" "$HERE/metad_job.py" --arm $arm --out "$d" --run-dir "$LRUN/r${r}_$arm" "${COMMON[@]}" \
      > "$d/console.log" 2>&1 || echo "r${r}_$arm rc=$?" >> "$OUT/rc.txt"
    echo "r${r}_$arm $(echo "$(date +%s.%N) - $t0" | bc)" >> "$OUT/process_wall.txt"
    for f in colvar.dat bias_versions.jsonl state.json identity.json; do cp "$LRUN/r${r}_$arm/$f" "$d/" 2>/dev/null || true; done
  done
done
{ date -Is; uptime; } >> "$OUT/run.txt"
echo done > "$OUT/done.txt"
