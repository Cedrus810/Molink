#!/bin/bash
# run_gpu.sh:在本机 GPU 上编 x、y、alone,然后跑 check.py。先在 CPU 上跑 export.sh
set -eo pipefail
export JAX_MLP_TAG=20261224a; source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261223d 20261223d; cd $ROOT/experiments/2026-12-24_links
if [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]]; then A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; else A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; fi
for k in x y alone; do d=models/$k; o=${d}_$A; [[ -f $o/meta.json ]] && continue; mkdir -p $o; cp $d/{model.mlir,compile_options.pb} $o/
  $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1 < /dev/null && $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A && echo "$o ok"; done
export JAX_PLATFORMS=cpu PYTHONPATH="$PWD:$PYTHONPATH"; LD_PRELOAD="$SHIM" exec "$ENV/bin/python" check.py
