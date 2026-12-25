#!/bin/bash
# host-b 一圈:单元测试(CPU,每个文件一个进程,8 路)+ 全量 GPU 回归(插件 20261223c,jax_mlp 20261223b)。汇总 unit/summary.txt、gpu/summary.txt,都完了 touch done
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-23_round_fulda; R=${MOLINK_ROOT:-$HOME/molink}; cd $R; date -Is > $H/started
unit() { export H PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu OPENMM_CPU_THREADS=2 PY=$HOME/miniforge3/envs/openmm_dev/bin/python
  ( ls -S tests/test_*.py tests/observer/test_*.py tests/runtime/test_*.py; echo HIR ) | xargs -P 8 -I{} bash -c 'f={}; n=$(echo $f | tr / _)
    if [[ $f == HIR ]]; then cd physics/hamiltonianir; $PY -m pytest -q -p no:cacheprovider > $H/unit/HIR.log 2>&1; rc=$?; else $PY -m pytest -q -p no:cacheprovider $f > $H/unit/$n.log 2>&1; rc=$?; fi
    echo "$rc $n: $(tail -1 $H/unit/$n.log)" >> $H/unit/summary.txt'; echo "end $(date -Is)" >> $H/unit/summary.txt; }
unit &
OUT=$H/gpu PLUGIN_TAG=20261223c JAX_MLP_TAG=20261223b bash experiments/2026-12-22_regression/regress_fulda.sh
wait; touch $H/done
