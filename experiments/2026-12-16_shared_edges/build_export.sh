#!/bin/bash
# P4 共享边(docs/MODULE_DATAFLOW_DESIGN.md §8)。kasuga01 只用 CPU:编 jax_mlp(新目录,不覆盖已登记的 build/jax_mlp-20261216)
# 与 edge_builder;pair_mlp(cubic 306 原子,周期)导出两份:X = 按边压实(C = 46665,C2 = 9000),Y = shared_edges(E = 9000)。
# openmm_dev 只读使用。冒烟,不可续跑。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=$ROOT/experiments/2026-11-19_dpa4_openmm/inputs
J=$ROOT/experiments/2026-11-25_jaxmlp_base
CXX="$ENV/bin/x86_64-conda-linux-gnu-c++"
OUT="$HERE/build"; mkdir -p "$OUT"
{ date -Is; hostname; uptime; } > "$HERE/build.txt"
CXX="$CXX" bash "$ROOT/sdk/modules/jax_mlp/build.sh" "$ROOT/build/jax_mlp-20261216df" > "$OUT/jax_mlp_build.log" 2>&1
source "$ROOT/projects/openmm-kokkos/env.sh"
cmake -S "$ROOT/sdk/modules/edge_builder" -B "$ROOT/build/edge_builder-20261216" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" \
    > "$OUT/edge_builder_configure.log" 2>&1
cmake --build "$ROOT/build/edge_builder-20261216" --parallel 8 > "$OUT/edge_builder_build.log" 2>&1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT
cd "$ROOT"
common=(--model molink.jaxmlp.models.pair_mlp:load --model-config "$J/pair_mlp.json" --cfg $P/cfg.npz --case cubic
        --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic,md)
"$ENV/bin/python" -m molink.jaxmlp.export "${common[@]}" --capacity 46665 --pair-capacity 9000 --out "$HERE/x_compact" \
    > "$OUT/export_x.log" 2>&1
"$ENV/bin/python" -m molink.jaxmlp.export "${common[@]}" --shared-edges --pair-capacity 9000 --out "$HERE/y_shared" \
    > "$OUT/export_y.log" 2>&1
echo "[$(date -Is)] done" >> "$HERE/build.txt"
