"""Python side of the GPU Cross-PME module (plan Task 4b): build the MOLINKForce that adds theta * X_ab.

Runtime (docs/AUDIT_2026-12-15.md §1):
  HDEX_MOLINK_BUILD   MOLINK CUDA build dir with python/molinkforce.py and plugins/ (default: the build openmm-ES uses)
  HDEX_CROSS_PME_LIB  path of libhdex_cross_pme.so (default: projects/hdex/build/cross_pme/)
Phi readout: every pair has its own force group and a probe global; probe = 1 makes the module report X_ab with
zero force, so ``getState(getEnergy=True, groups={g})`` returns Phi without running a step.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from math import pi
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as u

from .cross_pme_numpy import influence_function
from .polarization import find_nonbonded

DEFAULT_MOLINK_BUILD = "/home/ruigengji/molink/projects/openmm-kokkos/build/b6-20261127T102558/cuda"
DEFAULT_LIB = str(Path(__file__).resolve().parents[3] / "build" / "cross_pme" / "libhdex_cross_pme.so")


@lru_cache(maxsize=1)
def molinkforce():
    build = os.environ.get("HDEX_MOLINK_BUILD", DEFAULT_MOLINK_BUILD)
    openmm.Platform.loadPluginsFromDirectory(os.path.join(build, "plugins"))
    sys.path.insert(0, os.path.join(build, "python"))
    import molinkforce as mod  # noqa: E402

    return mod


def module_library() -> str:
    lib = os.environ.get("HDEX_CROSS_PME_LIB", DEFAULT_LIB)
    if not os.path.isfile(lib):
        raise FileNotFoundError(f"Cross-PME module {lib} not built (run src/hdex/pme/cuda/build.sh)")
    return lib


def coulomb_constant() -> float:
    from ..operators.reference import coulomb_constant as c

    return c()


def cross_pair_inputs(system: openmm.System, atom_group: np.ndarray, ga: int, gb: int):
    """Atoms of a and b, all charges, excluded pairs oriented (i in a, j in b)."""
    _, nb = find_nonbonded(system)
    q = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(nb.getNumParticles())])
    a = np.flatnonzero(atom_group == ga)
    b = np.flatnonzero(atom_group == gb)
    excl = []
    for i in range(nb.getNumExceptions()):
        p1, p2, *_ = nb.getExceptionParameters(i)
        g1, g2 = int(atom_group[p1]), int(atom_group[p2])
        if g1 == ga and g2 == gb:
            excl.append((p1, p2))
        elif g1 == gb and g2 == ga:
            excl.append((p2, p1))
    return a, b, q, excl


def make_cross_pme_force(system: openmm.System, atom_group: np.ndarray, ga: int, gb: int, pme_params, box_nm,
                         theta_param: str, probe_param: str, force_group: int, defect: int = 0,
                         fft: str = "single"):
    """MOLINKForce adding theta * X_ab (X_ab = q_a^T K q_b on PME parameters ``pme_params``) for a fixed box."""
    mf = molinkforce()
    _, nb = find_nonbonded(system)
    alpha, nx, ny, nz = pme_params
    cutoff = nb.getCutoffDistance().value_in_unit(u.nanometer)
    box = np.asarray(box_nm, float)
    C = coulomb_constant()
    G = influence_function(box, alpha, (nx, ny, nz), C)
    a, b, q, excl = cross_pair_inputs(system, atom_group, ga, gb)
    vol = abs(np.linalg.det(box))
    background = -C * pi * q[a].sum() * q[b].sum() / (vol * alpha**2)
    cfg = {  # json.dumps writes floats with round-trip precision
        "grid": [int(nx), int(ny), int(nz)],
        "alpha": float(alpha),
        "cutoff": float(cutoff),
        "coulomb": float(C),
        "background": float(background),
        "box_ref": [float(v) for v in box.ravel()],
        "a": [int(i) for i in a],
        "b": [int(i) for i in b],
        "excluded": [int(v) for pair in excl for v in pair],
        "excluded_minimum_image": bool(nb.getExceptionsUsePeriodicBoundaryConditions()),
        "fft": fft,  # "double" | "single"
    }
    if defect:
        cfg["defect"] = int(defect)  # tests only (defect injection)
    text = json.dumps(cfg)
    f = mf.MOLINKForce("abi.module")
    f.setModuleLibrary(module_library())
    f.setModuleConfig(text)
    f.addGlobalParameter(theta_param, 0.0)
    f.addGlobalParameter(probe_param, 0.0)
    f.addPerParticleParameter("q")
    for i in range(system.getNumParticles()):
        f.addParticle([float(q[i])])
    f.addTable("G", [int(G.size)])
    f.setTableValues(0, np.ascontiguousarray(G).ravel().tolist())
    f.addNeighborList("ab", [int(i) for i in a], [int(i) for i in b], cutoff)
    f.setForceGroup(force_group)
    f.setName(f"hdex:cross_pme[{ga},{gb}]")
    return f
