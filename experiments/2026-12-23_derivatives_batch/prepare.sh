#!/bin/bash
# soft_pair 的三种导出(CPU),再在本机 GPU 上编。用法:prepare.sh
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-23_derivatives_batch; O=$H/models; cd $H
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R:$H; PY=$HOME/miniforge3/envs/openmm_dev/bin/python
echo "{\"params\": \"$R/experiments/2026-12-22_reduction/models/pair_b.npz\"}" > $O/soft.json
ex() { JAX_PLATFORMS=cpu $PY -m molink.jaxmlp.export --cfg $HOME/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz --case cubic --model soft_pair:load \
  --model-config $O/soft.json --quantities virial,atom_energies,parameter_derivatives --pair-capacity 9000 "$@" | tail -1; }
ex --capacity 46665 --out $O/soft_x & ex --shared-edges --out $O/soft_y & ex --shared-vec --out $O/soft_v & wait
source $R/experiments/2026-12-22_reduction/env.sh 20261223b 20261222r; cd $O
if [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]]; then A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; else A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; fi
for d in soft_x soft_y soft_v; do o=${d}_$A; mkdir -p $o; cp $d/{model.mlir,compile_options.pb} $o/; $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1; echo "$o jaxc=$?"
  $PY -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A; done
