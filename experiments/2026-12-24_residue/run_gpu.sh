#!/bin/bash
# run_gpu.sh compile <模型…> | static | nve [fs]:插件、edge_builder 20261223d,jax_mlp 20261224a;先跑 export.sh。compile 已编好的跳过
set -eo pipefail
export JAX_MLP_TAG=20261224a; source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; cd $ROOT/experiments/2026-12-24_residue
if [[ $1 == compile ]]; then shift
  if [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]]; then A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; else A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; fi
  for k in "$@"; do d=models/$k; o=${d}_$A; [[ -s $o/model.pjrt ]] && continue; mkdir -p $o; cp $d/{model.mlir,compile_options.pb} $o/
    $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A
    $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1 < /dev/null && echo "$o ok" || { rm -f $o/model.pjrt; tail -5 $o/jaxc.log; exit 1; }; done; exit 0; fi
export JAX_PLATFORMS=cpu PYTHONPATH="$PWD:$PYTHONPATH"; LD_PRELOAD="$SHIM" exec "$ENV/bin/python" -u check.py "$@"
