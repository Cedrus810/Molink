# DPA4（DeepmdForce）用 openmm_dpa4c（生产环境，只读使用），同 experiments/2026-11-19_dpa4_molink_run/run.sh
ROOT=/home/ruigengji/molink
export PYTHONPATH="$ROOT:$ROOT/physics/hamiltonianir/src:/home/ruigengji/OpenMMML-DPA4C/build/python:$(pwd)" \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
