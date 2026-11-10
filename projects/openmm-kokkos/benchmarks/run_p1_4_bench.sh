#!/usr/bin/env bash
# P1-4: 挂/不挂约束插件的 µs/step 对照 + nsys 拷贝计数。GPU 节点上执行:
#   bash benchmarks/run_p1_4_bench.sh [build_dir]
# 输出: results/P1-4/bench_<host>.txt, results/P1-4/nsys_<host>/
# 每次运行约 3-4 分钟(kasuga01 2080 Ti); 重跑覆盖。体系先由 benchmarks/systems/make_systems.py 生成。
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${1:-$ROOT/build-k01/cuda-plugin}"  # 不叫 BUILD: conda 编译器激活会导出 BUILD
cd "$ROOT"
source env.sh   # env 的 activate.d 引用未设变量, 必须在 set -u 之前
set -uo pipefail
BIN="$BUILD_DIR/bench_kokkos_force"
HOST="$(hostname)"
OUT="$ROOT/results/P1-4/bench_${HOST}${BENCH_TAG:+_$BENCH_TAG}.txt"  # BENCH_TAG 区分不同条件(如 shim)
NSYS_OUT="$ROOT/results/P1-4/nsys_${HOST}${BENCH_TAG:+_$BENCH_TAG}"
mkdir -p "$NSYS_OUT"

# 计时结果要求 GPU 上无其他计算进程(CONSTRUCTION_PLAN §0.2)。
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -ne 0 ]; then
    echo "ABORT: $others other compute process(es) on GPU" >&2
    exit 1
fi

{
    date -Is
    nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.limit --format=csv
} > "$OUT"

declare -A STEPS=([ala_explicit]=2000 [dhfr_explicit]=1000 [water_9nm]=400)
for sys in ala_explicit dhfr_explicit water_9nm; do
    for prec in single mixed; do
        for variant in base kokkos cef; do
            "$BIN" "benchmarks/systems/$sys" "$prec" "$variant" "${STEPS[$sys]}" 5 500 2>&1 | grep '^BENCH' | tee -a "$OUT"
        done
    done
done

# nsys: 同体系同步数, base vs kokkos 的 GPU 拷贝次数/字节。相等即插件路径不增加拷贝。
for variant in base kokkos; do
    nsys profile --trace=cuda --force-overwrite=true -o "$NSYS_OUT/dhfr_mixed_${variant}" \
        "$BIN" benchmarks/systems/dhfr_explicit mixed "$variant" 500 1 100 > "$NSYS_OUT/dhfr_mixed_${variant}.log" 2>&1
    nsys stats --report cuda_gpu_mem_size_sum,cuda_gpu_kern_sum --format csv \
        "$NSYS_OUT/dhfr_mixed_${variant}.nsys-rep" > "$NSYS_OUT/dhfr_mixed_${variant}_stats.csv" 2>&1
done
echo "done: $OUT"
