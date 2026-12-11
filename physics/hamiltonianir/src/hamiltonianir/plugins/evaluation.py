"""Evaluation integration for admitted plugins (ADR-004 P2, semantics
§7a). An admitted plugin evaluates as an energy term alongside the
system's native terms, in the numpy reference backend only (v0.1).

Discipline carried over from admission:

- admission validity is RE-CHECKED here (verdict + both content hashes);
  a stale admission never evaluates (HI-PLG-007);
- displaced terms are replaced, never added to;
- role_in_hamiltonian="observable" terms are reported but excluded from
  totals — the per-item role declaration is enforced, not advisory;
- accumulation order is fixed: native declaration order, then plugins
  sorted by name, so merged reports stay bit-reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import (EvaluationError, PluginAdmissionError,
                                  SemanticsError)
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.plugins.admission import AdmissionReport, declaration_hash
from hamiltonianir.plugins.oracle import (call_plugin, load_entry_point,
                                          selection_indices)
from hamiltonianir.plugins.schema import PluginDoc
from hamiltonianir.plugins.static_checks import bind_params
from hamiltonianir.serialization.hashing import content_hash

# (declaration, its admission report, supplied parameter (value, unit) pairs)
PluginSpec = tuple[PluginDoc, AdmissionReport,
                   Mapping[str, tuple[float, str]]]


@dataclass(frozen=True)
class PluginEvaluation:
    """Merged evaluation result plus composition metadata."""
    report: EnergyReport
    displaced_terms: tuple[str, ...]
    observable_terms: tuple[str, ...]   # reported, excluded from totals
    plugin_names: tuple[str, ...]


def _system_box(system_doc: PhysicalSystemDoc) -> tuple[float, float, float] | None:
    if system_doc.boundary.type != "periodic":
        return None
    return tuple(float(v) for v, _ in system_doc.boundary.box_lengths)


def _check_admission_current(decl: PluginDoc, admission: AdmissionReport,
                             system_doc: PhysicalSystemDoc) -> None:
    if admission.verdict != "admitted":
        raise PluginAdmissionError(
            f"plugin {decl.name!r} has verdict {admission.verdict!r}; "
            "evaluation requires an admitted admission report",
            code="HI-PLG-007")
    if declaration_hash(decl) != admission.declaration_hash:
        raise PluginAdmissionError(
            f"plugin {decl.name!r}: declaration changed after admission "
            "(hash mismatch); re-admit before evaluating",
            code="HI-PLG-007")
    if content_hash(system_doc) != admission.system_hash:
        raise PluginAdmissionError(
            f"plugin {decl.name!r}: system changed after admission "
            "(hash mismatch); re-admit against the current system before "
            "evaluating",
            code="HI-PLG-007")


def evaluate_with_plugins(system_doc: PhysicalSystemDoc,
                          positions: np.ndarray,
                          plugins: Sequence[PluginSpec],
                          *,
                          lambdas: Mapping[str, float] | None = None,
                          ) -> PluginEvaluation:
    """Evaluate native terms (minus displaced) + admitted plugin terms.

    `plugins` is a sequence of (declaration, admission report, parameter
    values); each admission is re-validated against the CURRENT objects.
    """
    positions = np.asarray(positions, dtype=np.float64)
    n = len(system_doc.particles)
    if positions.shape != (n, 3):
        raise EvaluationError(
            f"positions must have shape ({n}, 3), got {positions.shape}",
            code="HI-EVL-001")
    if not np.all(np.isfinite(positions)):
        raise EvaluationError("positions contain non-finite values",
                              code="HI-EVL-001")
    lambdas = dict(lambdas) if lambdas else {}
    declared_lambdas = {lp.name for lp in system_doc.lambda_parameters}
    unknown = set(lambdas) - declared_lambdas
    if unknown:
        raise SemanticsError(
            f"unknown lambda parameter(s): {sorted(unknown)}",
            code="HI-SEM-001")

    # observable_record plugins are run by the runtime, never evaluated
    # as energy terms (ADR-006 decision 6)
    from hamiltonianir.plugins.schema import (ForceProviderDoc,
                                              ObservablePluginDoc)
    obs = sorted(decl.name for decl, _, _ in plugins
                 if isinstance(decl, ObservablePluginDoc))
    fps = sorted(decl.name for decl, _, _ in plugins
                 if isinstance(decl, ForceProviderDoc))
    if fps:  # ADR-008: the MOLINK runtime evaluates them inside OpenMM
        raise PluginAdmissionError(
            f"force_provider plugins {fps} are evaluated by the MOLINK "
            "runtime, not by evaluate_with_plugins (ADR-008)",
            code="HI-PLG-006")
    if obs:
        raise PluginAdmissionError(
            f"observable_record plugins {obs} are not energy terms and "
            "cannot be passed to evaluate_with_plugins (ADR-006)",
            code="HI-PLG-006")

    # duplicate plugin names are a composition conflict
    names = [decl.name for decl, _, _ in plugins]
    if len(set(names)) != len(names):
        raise PluginAdmissionError(
            f"the same plugin is supplied twice: {sorted(names)}",
            code="HI-PLG-006")

    for decl, admission, _ in plugins:
        _check_admission_current(decl, admission, system_doc)

    # displacement: replaced terms, with single-displacement enforcement
    displaced: set[str] = set()
    for decl, _, _ in plugins:
        overlap = displaced & set(decl.displaces_terms)
        if overlap:
            raise PluginAdmissionError(
                f"terms {sorted(overlap)} are displaced by more than one "
                "plugin; each physical channel may be replaced only once",
                code="HI-PLG-006")
        displaced |= set(decl.displaces_terms)

    # native terms, minus displaced, via the reference interpreter
    native_terms = tuple(t for t in system_doc.energy_terms
                         if t.name not in displaced)
    filtered_doc = system_doc.model_copy(
        update={"energy_terms": native_terms})
    core = PhysicalSystem.from_doc(filtered_doc)
    base = NumPyReferenceInterpreter(core).evaluate(positions, lambdas)

    box = _system_box(system_doc)
    plugin_results: list[TermResult] = []
    observable: list[str] = []
    total_energy = base.total_energy
    total_forces = base.forces.copy()

    for decl in sorted((d for d, _, _ in plugins), key=lambda d: d.name):
        _, admission, param_values = next(
            (d, a, p) for d, a, p in plugins if d.name == decl.name)
        params = bind_params(decl, dict(param_values))
        idx = selection_indices(decl, system_doc)
        sub = positions[idx]
        ns_lambdas = {k: float(lambdas[k]) for k in decl.lambda_namespace}
        for name, value in ns_lambdas.items():
            if not 0.0 <= value <= 1.0:
                raise SemanticsError(
                    f"lambda {name!r} = {value} outside [0, 1]",
                    code="HI-SEM-003")
        fn = load_entry_point(decl)
        try:
            energy, forces = call_plugin(fn, sub, box, params,
                                         ns_lambdas or None)
        except PluginAdmissionError:
            raise
        except Exception as exc:  # noqa: BLE001 — plugin code is a boundary
            raise PluginAdmissionError(
                f"plugin {decl.name!r} raised {type(exc).__name__} at "
                f"evaluation: {exc}",
                code="HI-PLG-005") from exc

        scattered = np.zeros_like(positions)
        if forces is not None:
            scattered[idx] = forces   # selection rows are unique
        plugin_results.append(TermResult(decl.name, "plugin", energy,
                                         scattered))
        if decl.role_in_hamiltonian == "observable":
            observable.append(decl.name)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                total_energy = total_energy + energy
                total_forces = total_forces + scattered

    if not (np.isfinite(total_energy) and np.all(np.isfinite(total_forces))):
        raise EvaluationError(
            "non-finite total energy/forces after plugin accumulation",
            code="HI-EVL-002")

    report = EnergyReport(terms=tuple(base.terms) + tuple(plugin_results),
                          total_energy=total_energy,
                          forces=total_forces, lambdas=lambdas)
    return PluginEvaluation(
        report=report,
        displaced_terms=tuple(sorted(displaced)),
        observable_terms=tuple(sorted(observable)),
        plugin_names=tuple(sorted(names)),
    )
