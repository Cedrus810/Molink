"""FD noise measurement on ala2 (Task 2): abs error per channel vs step h, 30 random components, 4 directions."""
import sys
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/operators")
import numpy as np, openmm.unit as u
from conftest import load_ala2
from test_reference import ala2_groups, _cutoff_margin
from hdex.ir.decompose import decompose_system
from hdex.operators.reference import ReferenceChannelEvaluator
from hdex.pme import polarization as P
ts = load_ala2(); g = ala2_groups(ts); d = decompose_system(ts.system, g)
ev = ReferenceChannelEvaluator(ts.system, d)
n = ts.positions.shape[0]
rc = 0.9
base = ev.evaluate(ts.positions, ts.box)
for seed, natoms in ((1, 30), (2, 30), (3, 30)):
    rng = np.random.default_rng(seed)
    flat = rng.choice(3 * n, size=natoms, replace=False)
    margin = _cutoff_margin(ts.positions, ts.box, np.unique(flat // 3), rc)
    v = np.zeros(3 * n); v[flat] = rng.choice([-1.0, 1.0], size=natoms); v = v.reshape(n, 3)
    an = np.einsum("cij,ij->c", base.forces, v)
    for h in (margin / (4 * np.sqrt(3)), 1e-5, 1e-4):
        ep = ev.evaluate(ts.positions + h * v, ts.box).energy
        em = ev.evaluate(ts.positions - h * v, ts.box).energy
        fd = -(ep - em) / (2 * h)
        err = np.abs(fd - an)
        i = np.argmax(err)
        print(f"seed {seed} margin {margin:.2e} h {h:.2e} (safe={h<=margin/(4*np.sqrt(3))+1e-15}) max abs err {err[i]:.3e} in {base.registry.keys[i]} (|an|={abs(an[i]):.3e}); median {np.median(err):.2e}")
