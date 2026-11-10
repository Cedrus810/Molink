#!/usr/bin/env bash
# PythonForce(NumPy / JAX)开销基准, 与 run_p1_4_bench.sh 同体系同口径(mixed 精度)。GPU 节点上执行:
#   bash benchmarks/run_pythonforce_bench.sh
# 输出: results/P1-4/bench_pythonforce_<host>.txt(重跑覆盖; kasuga01 约 3 分钟)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source env.sh   # env 的 activate.d 引用未设变量, 必须在 set -u 之前
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
OUT="$ROOT/results/P1-4/bench_pythonforce_$(hostname).txt"

others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -ne 0 ]; then
    echo "ABORT: $others other compute process(es) on GPU" >&2
    exit 1
fi
{
    date -Is
    nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
    python -c "import openmm, jax, numpy; print('openmm', openmm.__version__, 'jax', jax.__version__, 'numpy', numpy.__version__)" 2>/dev/null
} > "$OUT"

declare -A STEPS=([ala_explicit]=1000 [dhfr_explicit]=400 [water_9nm]=100)
for sys in ala_explicit dhfr_explicit water_9nm; do
    for variant in base cef py_numpy py_jax; do
        python benchmarks/bench_pythonforce.py "benchmarks/systems/$sys" mixed "$variant" "${STEPS[$sys]}" 5 200 2>&1 \
            | grep '^BENCH' | tee -a "$OUT"
    done
done
echo "done: $OUT"
