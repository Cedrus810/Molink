#!/usr/bin/env bash
# P0-3 互操作实验批量运行(CONSTRUCTION_PLAN §2 P0-3)。GPU 节点上执行:
#   bash tests/run_p0_3.sh [build_dir]
# 输出: results/P0-3/<host>/  (每实验一个日志; 重跑覆盖, 单次全程约数分钟)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${1:-$ROOT/build-k01/cuda-plugin}"  # 不叫 BUILD: conda 编译器激活会导出 BUILD=x86_64-conda-linux-gnu
cd "$ROOT"
source env.sh   # env 的 activate.d 引用未设变量, 必须在 set -u 之前
set -uo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false
BIN="$BUILD_DIR/interop_experiments"
OUT="$ROOT/results/P0-3/$(hostname)"
SAN="${COMPUTE_SANITIZER:-/opt/cuda/bin/compute-sanitizer}"
mkdir -p "$OUT"

{
    date -Is
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
} > "$OUT/gpu_state.txt" 2>&1

for order in openmm-first kokkos-first; do
    for exp in B A C1 C2 X; do
        "$BIN" "$order" "$exp" > "$OUT/${order}_${exp}.log" 2>&1
        echo "$order $exp exit=$?"
    done
done
# D 是计时实验: GPU 上有其他计算进程时数字无效(CONSTRUCTION_PLAN §0.2), 跳过并记录。
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -eq 0 ]; then
    "$BIN" openmm-first D > "$OUT/openmm-first_D.log" 2>&1; echo "openmm-first D exit=$?"
else
    echo "D skipped: $others other compute process(es) on GPU at $(date -Is)" | tee "$OUT/openmm-first_D.SKIPPED"
fi

for exp in B A C2 X; do
    "$SAN" --tool memcheck --leak-check no "$BIN" openmm-first "$exp" > "$OUT/sanitizer_memcheck_${exp}.log" 2>&1
    echo "memcheck $exp exit=$?"
done
for exp in A X; do
    "$SAN" --tool racecheck "$BIN" openmm-first "$exp" > "$OUT/sanitizer_racecheck_${exp}.log" 2>&1
    echo "racecheck $exp exit=$?"
done

nsys profile --trace=cuda --force-overwrite=true -o "$OUT/nsys_openmm-first_A" "$BIN" openmm-first A > "$OUT/nsys_run_A.log" 2>&1
nsys stats --report cuda_gpu_mem_size_sum,cuda_gpu_kern_sum --format csv "$OUT/nsys_openmm-first_A.nsys-rep" > "$OUT/nsys_stats_A.csv" 2>&1
echo "nsys exit=$?"
