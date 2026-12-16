"""Shared fixtures: only existing systems, read-only (plan D6).

ala2  : openmmtools data/alanine-dipeptide-explicit (prmtop + crd), PME 0.9 nm, HBonds, rigid water
DHFR  : openmmtools data/dhfr (JAC.prmtop + JAC.inpcrd), PME 0.9 nm, HBonds, rigid water, 23,558 atoms
PTP1B : openmm-ES experiments/2026-11-22_ptp1b_system/closed (system.xml + equil_state.xml), 48,652 atoms
"""

from __future__ import annotations

import functools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import openmm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402

OMT_DATA = Path(openmm.__file__).resolve().parents[1] / "openmmtools" / "data"
PTP1B_DIR = Path("/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_system/closed")
PTP1B_CVS = Path("/home/ruigengji/molink/experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/cvs.json")


@dataclass
class TestSystem:
    name: str
    system: openmm.System
    topology: app.Topology
    positions: np.ndarray  # nm, (n, 3)
    box: np.ndarray  # nm, (3, 3)


def _amber(name, prmtop, crd) -> TestSystem:
    top = app.AmberPrmtopFile(str(prmtop))
    crd = app.AmberInpcrdFile(str(crd))
    system = top.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * u.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=5e-4,
    )
    box = np.array(crd.getBoxVectors().value_in_unit(u.nanometer))
    system.setDefaultPeriodicBoxVectors(*crd.getBoxVectors())
    pos = np.array(crd.getPositions().value_in_unit(u.nanometer))
    return TestSystem(name, system, top.topology, pos, box)


@functools.lru_cache(maxsize=None)
def load_ala2() -> TestSystem:
    d = OMT_DATA / "alanine-dipeptide-explicit"
    return _amber("ala2", d / "alanine-dipeptide.prmtop", d / "alanine-dipeptide.crd")


@functools.lru_cache(maxsize=None)
def load_dhfr() -> TestSystem:
    d = OMT_DATA / "dhfr"
    return _amber("dhfr", d / "JAC.prmtop", d / "JAC.inpcrd")


@functools.lru_cache(maxsize=None)
def load_ptp1b() -> TestSystem:
    system = openmm.XmlSerializer.deserialize((PTP1B_DIR / "system.xml").read_text())
    state = openmm.XmlSerializer.deserialize((PTP1B_DIR / "equil_state.xml").read_text())
    pdb = app.PDBFile(str(PTP1B_DIR / "equil.pdb"))
    pos = np.array(state.getPositions().value_in_unit(u.nanometer))
    box = np.array(state.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    return TestSystem("ptp1b", system, pdb.topology, pos, box)


def ptp1b_pocket_residues() -> list[int]:
    """Residues (topology index) of the atoms in the openmm-ES PTP1B C2 CVs (WPD loop torsions),
    plus the P-loop C215 and R221 (topology index = native - 2), so the pocket is non-contiguous."""
    top = load_ptp1b().topology
    atom_res = {a.index: a.residue.index for a in top.atoms()}
    cvs = json.loads(PTP1B_CVS.read_text())
    res = {atom_res[i] for cv in cvs for i in cv[1]}
    res |= {215 - 2, 221 - 2}
    return sorted(res)


def water_ion_atoms(top: app.Topology) -> list[int]:
    return [a.index for r in top.residues() if r.name in ("HOH", "WAT", "NA", "CL", "Na+", "Cl-") for a in r.atoms()]


@pytest.fixture(scope="session")
def ala2() -> TestSystem:
    return load_ala2()


@pytest.fixture(scope="session")
def dhfr() -> TestSystem:
    return load_dhfr()


@pytest.fixture(scope="session")
def ptp1b() -> TestSystem:
    return load_ptp1b()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running (>1 min); deselected unless HDEX_SLOW=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("HDEX_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow; set HDEX_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
