#!/bin/bash
# 模板模块(带 parameter_derivatives):新建、编译、在 CUDA 与 Reference 上验收
set -eo pipefail
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223b 20261222r; cd $ROOT/experiments/2026-12-23_derivatives_batch
[[ -d demo_deriv ]] || "$ENV/bin/python" -m molink.cli sdk new demo_deriv --dir demo_deriv
"$ENV/bin/python" -m molink.cli sdk build demo_deriv > out/sdk_build.txt 2>&1
for p in CUDA Reference; do LD_PRELOAD="$SHIM" "$ENV/bin/python" -m molink.cli sdk check demo_deriv --platform $p || true; done
