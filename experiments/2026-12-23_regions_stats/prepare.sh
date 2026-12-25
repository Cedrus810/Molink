#!/bin/bash
# prepare.sh <构建 tag>:区域文件、三种形式的导出(CPU),再在本机 GPU 上编。容量取 n(n-1)/2,不会溢出;共享边表按两个区域的并集留。
set -eo pipefail
R=${MOLINK_ROOT:-$HOME/molink}; H=$R/experiments/2026-12-23_regions_stats; O=$R/experiments/2026-12-22_region/models; TAG=${1:?用法: prepare.sh <tag>}
export JAX_MLP_TAG=$TAG; source $R/experiments/2026-12-22_reduction/env.sh $TAG $TAG; cd $H
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1; PY=$ENV/bin/python
JAX_PLATFORMS=cpu $PY prepare.py > out/terms.txt; cat out/terms.txt
U=$($PY -c "import json; n=len({i for t in json.load(open('models/terms.json')) for i in t['atoms']}); print(n*(n-1)//2)")
if [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]]; then A=sm_75; J=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc; else A=sm_120; J=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc; fi
ex() { JAX_PLATFORMS=cpu $PY -m molink.jaxmlp.export --model molink.jaxmlp.models.pair_mlp:load --model-config models/pair.json --periodic --quantities virial,atom_energies \
  --eval-pos $O/pos.npy --eval-box $O/box.npy --eval-tags a "$@" 2>&1 | tail -2; }
while read -r t n; do C=$((n * (n - 1) / 2))
  ex --region models/$t.json --capacity $C --pair-capacity $C --out models/${t}_x &
  ex --region models/$t.json --shared-edges --pair-capacity $C --superset-capacity $U --out models/${t}_y &
  ex --region models/$t.json --shared-vec --pair-capacity $C --superset-capacity $U --out models/${t}_v & wait
done < out/terms.txt
while read -r t n; do for k in x y v; do d=models/${t}_$k; o=${d}_$A; mkdir -p $o; cp $d/{model.mlir,compile_options.pb} $o/
  $J $MOLINK_PJRT_PLUGIN $o/model.mlir $o/compile_options.pb $o/model.pjrt > $o/jaxc.log 2>&1 < /dev/null && echo "$o ok" || echo "$o FAIL(见 jaxc.log)"
  $PY -c "import json,sys; m=json.load(open(sys.argv[1])); m['arch']=sys.argv[3]; json.dump(m,open(sys.argv[2],'w'),indent=1)" $d/meta.json $o/meta.json $A < /dev/null; done; done < out/terms.txt
