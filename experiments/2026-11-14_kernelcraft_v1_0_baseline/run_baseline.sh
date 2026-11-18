#!/usr/bin/env bash
# V1-0 正式 B1 基线(V0.1 kernel,ABI 5):两组依次跑;可续跑(已完成的 JSON 跳过)。
# 用法(仓库根目录):experiments/2026-11-14_kernelcraft_v1_0_baseline/run_baseline.sh <机器标签>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="$1"
OUT=experiments/2026-11-14_kernelcraft_v1_0_baseline
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" --tag "$TAG" --configs C0,C1,C2,C3 --sizes 1000,4096,10648
"$PY" benchmarks/kernelcraft/run_c0c3.py "$OUT" --tag "$TAG" --configs K0,K2,K8,K32 --sizes 1000,4096
echo "ALL DONE $TAG"
