#!/bin/bash
# compile.sh <架构,如 sm_86>:在要用的 GPU 上把普通版 MACE 编成这个架构的 model.pjrt;已有的跳过
set -eo pipefail
A=$1; R=${MOLINK_ROOT:-$HOME/molink}; SRC=$R/experiments/2026-12-22_tyk2_mlmm/models/mace_reg; D=${SRC}_$A
[[ -s $D/model.pjrt ]] && { echo "$D 已编好"; exit 0; }
source $R/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d
mkdir -p $D; cp $SRC/{model.mlir,compile_options.pb} $D/
$ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $SRC/meta.json $D/meta.json $A
P=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
$R/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc $P $D/model.mlir $D/compile_options.pb $D/model.pjrt > $D/jaxc.log 2>&1 || { rm -f $D/model.pjrt; cat $D/jaxc.log; exit 1; }
echo "$D 编好"
