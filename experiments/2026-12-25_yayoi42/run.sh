#!/bin/bash
# run.sh compile_region | mts <输出文件> | hessian:RTX 4080 SUPER(sm_89)。插件、edge_builder 20261223d,jax_mlp 20261224a
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; W=$R/experiments/2026-12-25_yayoi42; export JAX_MLP_TAG=20261224a CUEQUIVARIANCE_OPS_U1D_ALGOS=4
case $1 in
  compile_region)   # P22 的二肽模型;用 openmm_dev_cueq 的 xla 插件编,与 2026-12-24_hessian/run_gpu.sh cueq 装的同一个
    source $R/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; A=sm_89; SRC=$R/experiments/2026-12-22_region/models/mace_reg; D=${SRC}_$A
    [[ -s $D/model.pjrt ]] && { echo "$D 已编好"; exit 0; }
    mkdir -p $D; cp $SRC/{model.mlir,compile_options.pb} $D/
    $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $SRC/meta.json $D/meta.json $A
    $R/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc $MOLINK_PJRT_PLUGIN $D/model.mlir $D/compile_options.pb $D/model.pjrt > $D/jaxc.log 2>&1 || { rm -f $D/model.pjrt; tail -n 20 $D/jaxc.log; exit 1; }
    echo "$D 编好";;
  mts)   # P20 测速:TYK2 结合态,纯 MM、常规 ML/MM、隔 1/2/3/4 步,各 100 ps;隔 3 步以上已知会发散,可能在那里停
    source $R/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; F=$R/experiments/2026-12-23_tyk2_fe; cd $F
    export LEG=complex MODEL=naive PYTHONPATH="$F:$PYTHONPATH" MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
    LD_PRELOAD=$SHIM $ENV/bin/python -u mts_tyk2.py 100 > $W/$2 2>&1;;
  hessian)   # P22:jax 也在 GPU 上,每个方向的耗时;再算一次 66 列的频率
    bash $R/experiments/2026-12-24_hessian/run_gpu.sh cueq > $W/out/hessian_check.txt 2>&1 || echo "hessian check rc=$?"
    SCRIPT=freq.py bash $R/experiments/2026-12-24_hessian/run_gpu.sh cueq > $W/out/hessian_freq.txt 2>&1;;
esac
