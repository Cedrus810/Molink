"""Synthetic point-charge system for the Ewald oracle (Task 4a): built inside the test, no files."""
import numpy as np
import openmm
import openmm.unit as u


TRICLINIC = np.array([[3.0, 0.0, 0.0], [1.0, 2.9, 0.0], [-1.2, 0.9, 2.8]])  # reduced form, strongly skewed


def min_image(d, box):
    """OpenMM's minimum image for a reduced box (c, then b, then a)."""
    a, b, c = box
    d = d - np.floor(d[2] / c[2] + 0.5) * c
    d = d - np.floor(d[1] / b[1] + 0.5) * b
    return d - np.floor(d[0] / a[0] + 0.5) * a


def make_synthetic(n=200, L=3.0, n_p=30, n_l=20, q_p=1.0, q_l=-1.0, tol=5e-4, cutoff=1.0, seed=7, box=None):
    rng = np.random.default_rng(seed)
    box = np.diag([L, L, L]) if box is None else np.asarray(box, float)
    pos = []
    while len(pos) < n:  # no two charges closer than 0.15 nm (minimum image)
        c = rng.uniform(0, 1, 3) @ box
        if all(np.linalg.norm(min_image(c - p, box)) > 0.15 for p in pos):
            pos.append(c)
    pos = np.array(pos)
    perm = rng.permutation(n)
    P = np.sort(perm[:n_p])  # non-contiguous
    Lg = np.sort(perm[n_p:n_p + n_l])
    R = np.sort(perm[n_p + n_l:])
    q = rng.normal(0, 0.5, n)
    for idx, target in ((P, q_p), (Lg, q_l), (R, -(q_p + q_l))):
        q[idx] += (target - q[idx].sum()) / idx.size
    excluded = [(int(P[i]), int(Lg[i])) for i in range(5)] + [(int(P[i]), int(P[i + 1])) for i in range(5)]
    s = openmm.System()
    for _ in range(n):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors(*[openmm.Vec3(*row) for row in box])
    f = openmm.NonbondedForce()
    f.setNonbondedMethod(openmm.NonbondedForce.PME)
    f.setCutoffDistance(cutoff)
    f.setEwaldErrorTolerance(tol)
    f.setUseDispersionCorrection(False)
    for i in range(n):
        f.addParticle(float(q[i]), 0.3, 0.0)
    for i, j in excluded:
        f.addException(i, j, 0.0, 0.3, 0.0)
    s.addForce(f)
    groups = np.full(n, 2, dtype=np.int32)
    groups[P] = 0
    groups[Lg] = 1
    return s, pos, box, groups, excluded
