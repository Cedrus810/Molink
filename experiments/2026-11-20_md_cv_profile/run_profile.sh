#!/bin/bash
# M-D 第二段排先后:openmm-ES 复杂负载(31 个 CV,DHFR mixed,--no-metad)的 nsys,按 kernel 给各 CV 族排开销。
# 用户 2026-11-20:对计划表答"跑"。fulda 5090;等 GPU 空闲(最多 30 分钟)。不可续跑(短)。输出 runs/<stamp>/。
# 只读 openmm-ES 代码;复杂负载的 --outdir 指到本目录(不写 openmm-ES 仓)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
WL=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/complex_workload.py
OUT="$HERE/runs/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
check_gpu_idle() {
    local p u
    p="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    u="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)"
    [[ -z "${p//[[:space:]]/}" && "${u//[[:space:]]/}" -le 5 ]]
}
for i in $(seq 1 60); do check_gpu_idle && break; sleep 30; done
check_gpu_idle || { echo "ABORT: GPU busy for 30 min" >&2; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  /usr/local/bin/nsys --version; } > "$OUT/run.txt"
/usr/local/bin/nsys profile -t cuda -o "$OUT/complex" --force-overwrite true --export sqlite \
    "$PY" "$WL" --outdir "$OUT/job" --no-metad --steps 3000 --checkpoint-every 20 > "$OUT/console.log" 2>&1
echo "[$(date -Is)] profile done" >> "$OUT/run.txt"
/usr/local/bin/nsys stats --report cuda_gpu_kern_sum --format csv --output "$OUT/complex" "$OUT/complex.nsys-rep" > "$OUT/stats.log" 2>&1 || true
echo "[$(date -Is)] stats done" >> "$OUT/run.txt"
