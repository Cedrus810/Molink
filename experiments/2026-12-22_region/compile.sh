#!/bin/bash
source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_reduction/env.sh 20261222r 20261222r; cd ../2026-12-22_region/models
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]] && { A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; } || { A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; }
for d in mace_reg mace_alone; do ( o=${d}_$A; mkdir -p $o; cp $d/{model.mlir,compile_options.pb,cpu_ref_a.npz} $o/; $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1; echo "$o jaxc=$?"
  $ENV/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A ); done
