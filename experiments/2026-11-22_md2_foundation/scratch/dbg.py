import sys
sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.analysis import fusion
print("in vars after import:", "FUSIBLE_BATCH_TYPES" in vars(fusion))
from kernelcraft.api import operators_registry as reg
import numpy as np
reg.register_operator("dbg_op", dict(kind=reg.KIND_FORCE, domain="PerPair", params={"k": ("float", None)},
    inputs=(("positions", "t"),), outputs=(("forces", "t", "atomic_add"),), effects=("Read", "AtomicAdd"),
    accumulation="atomic", records=(), cutoff_box=False, fusion={"batch": True}, cost={"family": "distance", "size": "one"},
    oracle=lambda *a, **k: None))
print("registered fusion field:", reg.OPERATORS["dbg_op"]["fusion"])
print("batch_types:", sorted(reg.batch_types()))
print("fusion attr:", sorted(fusion.FUSIBLE_BATCH_TYPES))
print("in vars now:", "FUSIBLE_BATCH_TYPES" in vars(fusion))
