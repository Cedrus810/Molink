#!/usr/bin/env bash
# V1-7 正式消融:B1–B5 交错 × K0/K2/K8/K32 × N 1000/4096 + 负对照 S256 / L256(N 4096),3 次重复;可续跑。
# 用法(仓库根目录):experiments/2026-11-15_kernelcraft_v1_7_ablation/run_v17.sh <机器标签> <cost 常数表>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="$1"; CONSTS="$2"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python benchmarks/kernelcraft/ablation.py \
    experiments/2026-11-15_kernelcraft_v1_7_ablation --tag "$TAG" --consts "$CONSTS"
echo "ALL DONE $TAG"
