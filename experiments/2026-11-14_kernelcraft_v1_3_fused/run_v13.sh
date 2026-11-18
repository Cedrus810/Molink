#!/usr/bin/env bash
# V1-3 正式测速:同一代码、同一时段先 B1 unfused 再融合;可续跑(已完成的 JSON 跳过)。
# 用法(仓库根目录):experiments/2026-11-14_kernelcraft_v1_3_fused/run_v13.sh <机器标签>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="$1"
OUT=experiments/2026-11-14_kernelcraft_v1_3_fused
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler
ARGS=(--tag "$TAG" --configs K0,K2,K8,K32 --sizes 1000,4096 --prewarm-steps 2000)
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}"
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" "${ARGS[@]}" --fuse
echo "ALL DONE $TAG"
