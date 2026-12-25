#!/bin/bash
# run_gpu.sh:两种 λ 写法的对照;再用 molink fe prepare 开 λ = 0.5 的窗口,停在非保存步后续跑。插件、edge_builder 20261223d,jax_mlp 20261224a
set -eo pipefail
export JAX_MLP_TAG=20261224a W=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-24_mts_lambda MF=${MOLINK_ROOT:-$HOME/molink}/molink/forces/manifests/compose.yaml
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; export PYTHONPATH="$W:$PYTHONPATH"; cd $W
py() { LD_PRELOAD=$SHIM $ENV/bin/python -u "$@"; }
date +%T; py check.py same; date +%T
py check.py spec out/spec.json; py -m molink.cli fe prepare --spec out/spec.json --parameter lam --lambdas 0,0.5,1 --every 50 --out out/fe
for n in 500 1000; do py -m molink.cli run --manifest $MF --instance out/fe/w01/spec.json --driver check:driver --total-steps $n --out out/fe/w01/run; done
tail -n 5 out/fe/w01/run/energies.csv; tail -n 5 out/fe/w01/run/states.csv; date +%T; echo ALL DONE
