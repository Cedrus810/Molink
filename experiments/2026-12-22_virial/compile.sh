#!/bin/bash
# 在本卡上把 models/<名字> 编到 models/<名字>_<sm_XX>/model.pjrt(meta 写架构):compile.sh <模型名...>
cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_virial/models; source ../../2026-12-22_abi_v1/env_180.sh 20261222f 20261222f
if [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]]; then A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc
else A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; export MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so; fi
for d in "$@"; do o=${d}_$A; mkdir -p $o; cp $d/{model.mlir,compile_options.pb,cpu_ref_cubic.npz} $o/
  $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1; echo "$o jaxc=$?"
  $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A; done
