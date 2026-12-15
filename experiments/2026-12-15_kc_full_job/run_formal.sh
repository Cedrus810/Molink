#!/bin/bash
# TODO[2c] 正式计时:check 一次,再 ROUNDS 轮 × 四臂(base kcf kcu omm),每轮顺序按固定种子打乱,每次一个全新进程。
# 用法:HOST_TAG=fulda ENV=/home/canna/miniforge3/envs/openmm_dev LOCAL=/home/cyanus/molink_rt/kc_full_job ./run_formal.sh [OUTDIR]
#   ROUNDS(默认 5)、STEPS(默认 100000)。可续跑:已有 timing.json 的那次跳过(给 OUTDIR 即接着跑)。
#   SegmentRunner 的 checkpoint / colvar 写到 LOCAL(本地盘),每次跑完把 colvar.dat、bias_versions.jsonl、state.json、
#   identity.json 拷回 OUTDIR,checkpoint 留在本地。openmm_dev 只读。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
: "${HOST_TAG:?}" "${ENV:?}" "${LOCAL:?}"
ROUNDS=${ROUNDS:-5}; STEPS=${STEPS:-100000}
OUT="${1:-$HERE/${HOST_TAG}_$(date +%Y%m%dT%H%M%S)}"; mkdir -p "$OUT"
LRUN="$LOCAL/$(basename "$OUT")"; mkdir -p "$LRUN"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi14
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; echo "ROUNDS=$ROUNDS STEPS=$STEPS LRUN=$LRUN"; } >> "$OUT/run.txt"
COMMON=(--module "$ROOT/build/kc_module-abi14/libkernelcraft_module.so" --molink-build "$B/cuda"
        --calib-dir "$HERE/calib_cache" --steps "$STEPS" --segment 500 --checkpoint-every 10)
if [ ! -f "$OUT/check/check.json" ]; then
  "$ENV/bin/python" "$HERE/full_job.py" --mode check --out "$OUT/check" "${COMMON[@]}" > "$OUT/check.console" 2>&1 \
    || echo "check rc=$?" >> "$OUT/rc.txt"
fi
for r in $(seq 1 "$ROUNDS"); do
  order=$(python3 -c "import random; a=['base','kcf','kcu','omm']; random.Random(20261215+$r).shuffle(a); print(' '.join(a))")
  echo "round $r: $order" >> "$OUT/order.txt"
  for arm in $order; do
    d="$OUT/r${r}_$arm"
    [ -f "$d/timing.json" ] && continue
    rm -rf "$LRUN/r${r}_$arm"; mkdir -p "$d"
    t0=$(date +%s.%N)
    "$ENV/bin/python" "$HERE/full_job.py" --mode job --arm $arm --out "$d" --run-dir "$LRUN/r${r}_$arm" "${COMMON[@]}" \
      > "$d/console.log" 2>&1 || echo "r${r}_$arm rc=$?" >> "$OUT/rc.txt"
    echo "r${r}_$arm $(echo "$(date +%s.%N) - $t0" | bc)" >> "$OUT/process_wall.txt"
    for f in colvar.dat bias_versions.jsonl state.json identity.json; do
      cp "$LRUN/r${r}_$arm/$f" "$d/" 2>/dev/null || true
    done
  done
done
{ date -Is; uptime; } >> "$OUT/run.txt"
echo done > "$OUT/done.txt"
