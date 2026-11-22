import sys, copy, json
sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.verification import systems
from kernelcraft.runtime import force_region
spec, *_ = systems.cv_md_system(0, 0)
spec["operators"] = []
spec["contract"]["operators_declared"] = []
try:
    r = force_region.export(copy.deepcopy(spec), fuse=True)
    print("launches", [d["op_name"] for d in r["launches"]], "slots", len(r["slots"]), "n", r["n_atoms"])
except Exception as e:
    print("ERR", type(e).__name__, e)
spec["system"]["n_particles"] = 4096
try:
    r = force_region.export(copy.deepcopy(spec), fuse=True)
    print("n=4096 launches", [d["op_name"] for d in r["launches"]])
except Exception as e:
    print("ERR4096", type(e).__name__, e)
