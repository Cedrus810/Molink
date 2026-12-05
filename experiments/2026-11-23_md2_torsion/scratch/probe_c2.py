import sys, yaml
sys.path.insert(0, "/home/ruigengji/openmm-ES/src"); sys.path.insert(0, "/home/ruigengji/molink")
import openmm.app as app
from om_sampling.spec import config_from_dict
from om_sampling.cv.selection import resolve
d = yaml.safe_load(open("/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_cv/layer_C2.yaml"))
cfg = config_from_dict(d)
pdb = app.PDBFile(d["system"]["pdb"])
cvs = resolve(cfg.cvs, pdb.topology, pdb.topology.getNumAtoms())
for c in cvs[:4] + cvs[8:10] + cvs[-2:]:
    print(c.name, c.kind, getattr(c, "atoms", None), getattr(c, "args", None), getattr(c, "parameters", None), getattr(c, "pbc", None), getattr(c, "period", None))
b = cfg.biases[0]
print(b.kind, b.cvs[:3], {k: (v[:3] if isinstance(v, list) else v) for k, v in b.parameters.items()})
print(pdb.topology.getPeriodicBoxVectors())
