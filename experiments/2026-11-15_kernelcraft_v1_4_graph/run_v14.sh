#!/usr/bin/env bash
# V1-4 正式测速:同一代码、同一时段依次跑 B1 / B2(graph,重建路径)/ B2u(graph,更新路径)/
# B3(融合)/ B4(融合 + graph);可续跑(已完成的 JSON 跳过)。
# 用法(仓库根目录):experiments/2026-11-15_kernelcraft_v1_4_graph/run_v14.sh <机器标签>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="$1"
OUT=experiments/2026-11-15_kernelcraft_v1_4_graph
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler
ARGS=(--tag "$TAG" --configs K0,K2,K8,K32 --sizes 1000,4096 --prewarm-steps 2000)
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}"
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}" --graph instantiate
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}" --graph update
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}" --fuse
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}" --fuse --graph instantiate
echo "ALL DONE $TAG"
