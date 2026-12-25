"""Demo / test drivers for `molink run` (the driver seam of phase 1).

`molink run` does not own an MD engine: real OpenMM / KERNELCRAFT drivers arrive with host integration
(docs/RUNTIME_DESIGN.md §2.2 — openmm-ES uses all three layers today; R5 switches it to molink.runtime).
Until then, --driver takes a "module:func" from here (or anywhere): a callable (manifest, instance) ->

  * periodic_update: a bundle dict with keys
      context (OpenMM Context), target (CommitTarget), readout (Readout), identity (Identity),
      local_schedule (LocalSchedule, optional — path A), config (duck: .extra["sidecar"] / .biases / .to_dict();
      required for sidecar), spec (MethodSpec; required for sidecar), segment_steps (int, must equal the manifest
      timing);
  * observer: an openmm.app.Simulation (the ObserverReporter is attached by `molink run` and stepped);
  * force_provider (adapter openmm_force): a dict with system (openmm.System without the module force), positions
      (nm), integrator (left out when the composition has mts), platform (name), and optionally properties, box (3x3 nm), temperature (K) + seed,
      report_interval (steps) — `molink run` attaches the module (molink.forces.attach), creates the Context and steps.

This module builds a tiny deterministic 8-particle synthetic MD (Reference platform) so the whole runtime is
exercisable without a production system. It is a demo seam, not a sampling method.
"""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.unit as u

from .interfaces import MethodSpec
from .reference_methods import scheduled_values_from

N_PARTICLES = 8
BIAS = {"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": [200.0],
        "update_schedule": [{"step": 0, "at": [-1.2]}, {"step": 400, "at": [1.0]}]}
AT_GLOBAL = "us_at_d"  # <bias>_<param>_<cv>


def _build_context(at0: float = -1.2, seed: int = 11):
    system = mm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N_PARTICLES - 1):
        bonds.addBond(i, i + 1, 0.25, 1000.0)
    system.addForce(bonds)
    rest = mm.CustomBondForce("0.5*us_k*(r-us_at_d)^2")
    rest.addGlobalParameter("us_k", 200.0)
    rest.addGlobalParameter(AT_GLOBAL, at0)
    rest.addBond(0, 1, [])
    system.addForce(rest)
    integrator = mm.VerletIntegrator(0.002 * u.picosecond)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    x = np.zeros((N_PARTICLES, 3))
    x[:, 0] = np.linspace(0.0, 0.25 * (N_PARTICLES - 1), N_PARTICLES)
    context.setPositions(x * u.nanometer)
    context.setVelocitiesToTemperature(300 * u.kelvin, seed)
    return system, context


# ---- demo-side CommitTarget / Readout / Identity / LocalSchedule / config ----


class DemoTarget:
    def __init__(self, names=(AT_GLOBAL,)):
        self.names = tuple(names)

    def parameters(self, context) -> dict:
        return {n: context.getParameter(n) for n in self.names}

    def set_parameters(self, context, values: dict) -> None:
        for g, v in values.items():
            context.setParameter(g, float(v))


class DemoReadout:
    cv_names = ["d"]
    cv_units = ["nm"]

    def values_from_state(self, st) -> list:
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        return [float(np.linalg.norm(x[0] - x[1]))]


class DemoIdentity:
    def __init__(self, bias: dict):
        self.bias = bias

    def identity_sections(self) -> dict:
        return {"cvs": {"d": {"kind": "distance", "atoms": [0, 1], "parameters": {}, "units": "nm"}},
                "biases": {self.bias["name"]: {
                    "kind": self.bias["kind"], "cvs": self.bias["cvs"],
                    "parameters": {k: v for k, v in self.bias.items()
                                   if k not in ("name", "kind", "cvs", "update_schedule")},
                    "update_schedule": list(self.bias.get("update_schedule", []))}}}


class DemoSchedule:
    def __init__(self, bias: dict):
        self.bias = bias

    def values(self, step: int) -> dict:
        return scheduled_values_from(self.bias, step)


class _DemoBias:
    """Duck bias for HELLO / SidecarProcess dump: carries the bias dict verbatim."""

    def __init__(self, d: dict):
        self.d = dict(d)

    def to_dict(self) -> dict:
        return dict(self.d)


class DemoConfig:
    """Duck config for SidecarRunner / SidecarProcess (.extra["sidecar"] / .biases / .to_dict())."""

    def __init__(self, bias: dict, sidecar: dict):
        self.bias = bias
        self.biases = [_DemoBias(bias)]
        self.extra = {"sidecar": dict({"method_factory": "molink.runtime.reference_methods:make_method"}, **sidecar)}

    def to_dict(self) -> dict:
        return {"cv_names": ["d"], "cv_periods": [0.0], "biases": [dict(self.bias)], **self.extra}


# ---- driver entry points ----------------------------------------------------


def build_periodic_bundle(manifest: dict, instance: dict) -> dict:
    """--driver for kind=periodic_update: the synthetic MD + the schedule-driven restraint."""
    timing = manifest["timing"]
    sidecar = manifest.get("process", {}).get("model") == "sidecar"
    _, context = _build_context()
    config = DemoConfig(BIAS, {"method": "schedule", "update_stride": int(timing.get("update_stride", 1))})
    bundle = {"context": context, "target": DemoTarget(), "readout": DemoReadout(),
              "identity": DemoIdentity(BIAS), "local_schedule": DemoSchedule(BIAS),
              "config": config, "segment_steps": int(timing["segment_steps"])}
    if sidecar:
        bundle["spec"] = MethodSpec("schedule", modes=("strict", "async"))
    return bundle


def build_observer_simulation(manifest: dict, instance: dict):
    """--driver for kind=observer: a tiny Simulation the ObserverReporter attaches to. Bonds-only chain (a stable
    1.4 nm span, no collapsing restraint); the module's expected scale is declared per instance as
    module.config.ref_extent (Å, the manifest's units.length) — e.g. 14.0 for this system."""
    import openmm.app as app

    system = mm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N_PARTICLES - 1):
        bonds.addBond(i, i + 1, 0.2, 1000.0)
    system.addForce(bonds)
    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("ALA", chain)
    for i in range(N_PARTICLES):
        topology.addAtom(f"C{i}", app.element.carbon, residue)
    integrator = mm.VerletIntegrator(0.002 * u.picosecond)
    simulation = app.Simulation(topology, system, integrator, mm.Platform.getPlatformByName("Reference"))
    x = np.zeros((N_PARTICLES, 3))
    x[:, 0] = np.linspace(0.0, 0.2 * (N_PARTICLES - 1), N_PARTICLES)
    simulation.context.setPositions(x * u.nanometer)
    simulation.context.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return simulation


def build_force_provider_md(manifest: dict, instance: dict) -> dict:
    """--driver for kind=force_provider (adapter openmm_force): the MD side WITHOUT the module's force — `molink run`
    attaches the module (molink.forces.attach) and creates the Context. Bonds-only 8-particle chain, Reference."""
    system = mm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N_PARTICLES - 1):
        bonds.addBond(i, i + 1, 0.25, 1000.0)
    system.addForce(bonds)
    x = np.zeros((N_PARTICLES, 3))
    x[:, 0] = np.linspace(0.0, 0.25 * (N_PARTICLES - 1), N_PARTICLES)
    x[:, 1] = 0.05 * np.arange(N_PARTICLES)
    return {"system": system, "positions": x, "integrator": mm.VerletIntegrator(0.002 * u.picosecond),
            "platform": "Reference", "temperature": 300.0, "seed": 11, "report_interval": 50}
