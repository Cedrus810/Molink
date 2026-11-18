#!/usr/bin/env bash
# V1-6 正式验证(分段线性标定版):全套测试 → 标定 → 验证 3 次重复。用法(仓库根目录):
#   experiments/2026-11-15_kernelcraft_v1_6_cost/run_v16.sh <机器标签>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="$1"
D=experiments/2026-11-15_kernelcraft_v1_6_cost
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler
P86=/home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python
"$P86" -m pytest compiler/kernelcraft/tests -q -p no:cacheprovider > "$D/tests_${TAG}_pw.log" 2>&1 || echo "TESTS FAILED"
"$P86" "$D/calibrate.py" "$D/consts_${TAG}_pw.json"
"$P86" "$D/validate.py" "$D/consts_${TAG}_pw.json" "$D/validate_${TAG}_pw.json" --repeats 3
echo "ALL DONE $TAG"
