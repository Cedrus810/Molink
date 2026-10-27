#!/usr/bin/env python3
"""Workload generator (CONSTRUCTION_PLAN P0.1): fixed-seed, reproducible
systems of three sizes. Requires OpenMM on the machine.

Presets (ARCH §11.2):
  water_1k   ~1k atoms   (launch/sync/framework overhead regime)
  water_10k  ~10k atoms  (GPU-resident / overlap regime)
  water_100k ~100k atoms (bandwidth / neighbor rebuild / PME regime)

Output per preset: system.xml + state.xml + meta.json.
Determinism: same seed + same OpenMM version => identical system.xml.
Waters sit on a jittered 0.31 nm grid — that spacing is ~1.0 g/cm^3 for
TIP3P — and the box is sized to the grid (no vacuum padding). Water geometry
is built at the TIP3P r_OH / H-O-H targets and projected onto the HBonds
constraints; the generator refuses to write a state that violates its own
constraints or has non-finite initial E/F.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

PRESETS = {
    # n_waters -> atoms = 3*n; grid side = ceil(cbrt(n))
    "water_1k": 340,      # 1020 atoms,  box ~2.17 nm
    "water_10k": 3400,    # 10200 atoms, box ~4.67 nm
    "water_100k": 33400,  # 100200 atoms, box ~10.0 nm
}
SPACING_NM = 0.31
JITTER_NM = 0.01
DEFAULT_SEED = 20261025

# TIP3P water geometry: r(O-H) and H-O-H angle; hydrogens are placed in the
# xy-plane from length and angle (dx = r*sin(a/2), dy = r*cos(a/2)), never
# from raw axis components — the old (x=0.09572, y=0.07587) form produced a
# 0.1221 nm bond, 27.6% longer than the system's own HBonds constraint.
R_OH_NM = 0.09572
ANGLE_HOH_DEG = 104.52
_OH_HALF = math.radians(ANGLE_HOH_DEG) / 2
OH_DX_NM = R_OH_NM * math.sin(_OH_HALF)
OH_DY_NM = R_OH_NM * math.cos(_OH_HALF)
OH_TOL_NM = 1e-4       # stored state must satisfy its own O-H constraints
ANGLE_TOL_DEG = 0.5


def generate(preset: str, out_dir: str, seed: int = DEFAULT_SEED) -> dict:
    import numpy as np
    import openmm as mm
    import openmm.app as app
    from openmm.app import ForceField, Topology
    from openmm.app.element import Element

    n_waters = PRESETS[preset]
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    top = Topology()
    chain = top.addChain("W")
    positions = []
    side = int(np.ceil(n_waters ** (1 / 3)))
    elem_o = Element.getBySymbol("O")
    elem_h = Element.getBySymbol("H")
    idx = 0
    outer = None
    for ix in range(side):
        if idx >= n_waters:
            break
        for iy in range(side):
            if idx >= n_waters:
                break
            for iz in range(side):
                if idx >= n_waters:
                    break
                cx = (ix + 0.5) * SPACING_NM + JITTER_NM * rng.standard_normal()
                cy = (iy + 0.5) * SPACING_NM + JITTER_NM * rng.standard_normal()
                cz = (iz + 0.5) * SPACING_NM + JITTER_NM * rng.standard_normal()
                res = top.addResidue("HOH", chain, id=str(idx + 1))
                # TIP3P geometry (nm): O at center; Hs placed from r_OH and
                # the H-O-H angle (see constants above)
                a_o = top.addAtom("O", elem_o, res)
                a_h1 = top.addAtom("H1", elem_h, res)
                a_h2 = top.addAtom("H2", elem_h, res)
                top.addBond(a_o, a_h1)
                top.addBond(a_o, a_h2)
                positions.append((cx, cy, cz))
                positions.append((cx + OH_DX_NM, cy + OH_DY_NM, cz))
                positions.append((cx - OH_DX_NM, cy + OH_DY_NM, cz))
                idx += 1

    box = side * SPACING_NM
    top.setPeriodicBoxVectors(((box, 0, 0), (0, box, 0), (0, 0, box)))

    ff = ForceField("amber14/tip3p.xml")
    system = ff.createSystem(top, nonbondedMethod=app.PME, constraints=app.HBonds)

    # topology as PDB: openmmml (MLPotential.createMixedSystem) consumes it
    with open(os.path.join(out_dir, "topology.pdb"), "w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(top, [mm.Vec3(*p) for p in positions] * mm.unit.nanometer, fh,
                              keepIds=True)

    with open(os.path.join(out_dir, "system.xml"), "w", encoding="utf-8") as fh:
        fh.write(mm.XmlSerializer.serialize(system))

    # state with deterministic velocities (Reference platform: node-portable).
    # Positions are built exactly on the constraint targets; applyConstraints
    # then projects out any residual violation, so the stored state starts on
    # the constraint manifold instead of importing a 27.6% O-H error.
    integ = mm.VerletIntegrator(0.001 * mm.unit.picoseconds)
    context = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([mm.Vec3(*p) for p in positions] * mm.unit.nanometer)
    context.applyConstraints(1e-7)
    context.setVelocitiesToTemperature(300 * mm.unit.kelvin, seed)
    context.applyVelocityConstraints(1e-7)
    state = context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    with open(os.path.join(out_dir, "state.xml"), "w", encoding="utf-8") as fh:
        fh.write(mm.XmlSerializer.serialize(state))

    # Refuse to ship a workload that violates its own constraints (F7
    # acceptance gate): O-H lengths, H-O-H angle, finite initial E/F.
    import numpy as np
    final_pos = state.getPositions(asNumpy=True).value_in_unit(mm.unit.nanometer)
    pos_o, pos_h1, pos_h2 = final_pos[0::3], final_pos[1::3], final_pos[2::3]
    r1 = np.linalg.norm(pos_h1 - pos_o, axis=1)
    r2 = np.linalg.norm(pos_h2 - pos_o, axis=1)
    cos_ang = np.einsum("ij,ij->i", pos_h1 - pos_o, pos_h2 - pos_o) / (r1 * r2)
    ang = np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))
    max_oh_err = float(np.max(np.abs(np.concatenate([r1, r2])) - R_OH_NM))
    max_ang_err = float(np.max(np.abs(ang - ANGLE_HOH_DEG)))
    e_state = context.getState(getEnergy=True, getForces=True)
    e_val = e_state.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    f_val = e_state.getForces(asNumpy=True).value_in_unit(
        mm.unit.kilojoule_per_mole / mm.unit.nanometer)
    if max_oh_err > OH_TOL_NM or max_ang_err > ANGLE_TOL_DEG:
        raise RuntimeError(
            f"generated geometry violates its own constraints: "
            f"max |r_OH - {R_OH_NM}| = {max_oh_err:.3e} nm (tol {OH_TOL_NM}), "
            f"max |angle - {ANGLE_HOH_DEG}| = {max_ang_err:.3e} deg (tol {ANGLE_TOL_DEG})")
    if not (np.isfinite(e_val) and bool(np.all(np.isfinite(f_val)))):
        raise RuntimeError("initial energy/forces are not finite")

    meta = {
        "preset": preset, "waters": n_waters, "atoms": 3 * n_waters,
        "seed": seed, "forcefield": "amber14/tip3p.xml", "constraints": "HBonds",
        "nonbonded": "PME", "box_nm": round(box, 4),
        "openmm_version": mm.__version__,
        "geometry": {
            "r_oh_nm": R_OH_NM, "angle_hoh_deg": ANGLE_HOH_DEG,
            "max_oh_error_nm": max_oh_err, "max_angle_error_deg": max_ang_err,
            "initial_energy_kjmol": e_val,
            "max_initial_force_kjmol_nm": float(np.max(np.linalg.norm(f_val, axis=1))),
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    try:
        meta = generate(args.preset, args.out, args.seed)
    except ImportError as exc:
        print(f"OpenMM not available on this machine ({exc}); "
              "run on a compute node or `pip install openmm`", file=sys.stderr)
        return 2
    print(f"generated {meta['preset']}: {meta['atoms']} atoms, box {meta['box_nm']} nm "
          f"(openmm {meta['openmm_version']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
