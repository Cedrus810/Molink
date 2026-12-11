"""Plugin admission declaration schema (chassis P1, ADR-004).

A plugin is admitted by DECLARATION, never by inference from code: the
author (or the delivery document) states what the code computes, and the
admission pipeline verifies the declaration. Models follow hir/schema.py
(decision D1): frozen pydantic, unknown fields forbidden, so declarations
cannot silently grow unstated semantics.

v0.1 scope (ADR-004):

- kind = "energy_term" only;
- callable contract (fixed, not declared per-plugin):
      fn(positions, box, params, lambdas) -> float | (float, forces)
  where `positions` are ONLY the declared selection's rows (canonical
  order, nm), `box` is None or (3,) box lengths in nm, `params` maps
  contract names to floats in the canonical unit of the declared
  dimension, `lambdas` maps the declared lambda_namespace to floats;
- analytic forces are REQUIRED for differentiability = "analytic" (the
  oracle verifies them against five-point finite differences);
- dU/dlambda contract and externally accumulated state are NOT admitted
  yet (HI-PLG-006): they need the lambda/steering evaluation path first.
"""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import _Doc
from hamiltonianir.units import parse_unit

PLUGIN_SCHEMA_VERSION = "0.1"


class PluginParamDoc(_Doc):
    name: str
    # Dimension the plugin expects. Values are supplied as (value, unit)
    # pairs and converted to the canonical unit of this dimension at
    # admission binding; the callable only ever sees canonical floats.
    unit: str
    description: str = ""

    @model_validator(mode="after")
    def _unit_parses(self) -> "PluginParamDoc":
        parse_unit(self.unit)  # HI-UNT-002 on failure
        return self


class PluginDoc(_Doc):
    schema_version: Literal["0.1"]
    name: str
    kind: Literal["energy_term"]
    # "module:attr" or "path/to/file.py:attr" (file path relative to the
    # admission caller's working directory).
    entry_point: str
    # Particle ids the term touches, in the SYSTEM's id space. Empty
    # tuple = all particles. The oracle passes only these rows to the
    # callable, and the double-counting audit intersects them with
    # existing terms' selections.
    selection_atoms: tuple[str, ...] = ()
    param_contract: tuple[PluginParamDoc, ...] = ()
    provides_forces: bool
    differentiability: Literal["analytic", "none"]
    # Role of this term inside H(q, p; lambda). This is the per-item
    # field the design discussion (4.6.2) requires: whether a correction
    # enters the dynamics, is used for reweighting only, or is a pure
    # observable is decided PER TERM, not globally.
    role_in_hamiltonian: Literal["dynamics", "reweighting", "observable"]
    has_external_state: bool = False
    provides_dudlambda: bool = False
    lambda_namespace: tuple[str, ...] = ()
    # Which physical channel this term claims. The audit uses it for the
    # "computed exactly once" rule (e.g. electrostatics, ADR-004).
    energy_channel: Literal["electrostatics", "dispersion", "bonded",
                            "bias", "custom"]
    # Existing system term names this plugin REPLACES. An admitted
    # plugin displacing terms must eventually be evaluated instead of
    # them (P2 integration); the static audit already checks the claim.
    displaces_terms: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistency(self) -> "PluginDoc":
        if not self.name:
            raise PluginAdmissionError(
                "plugin name must be non-empty", code="HI-PLG-001")
        module, sep, attr = self.entry_point.partition(":")
        if not sep or not module or not attr or ":" in attr:
            raise PluginAdmissionError(
                f"entry_point {self.entry_point!r} must be 'module:attr' "
                "or 'path/file.py:attr'",
                code="HI-PLG-001")
        if len(set(p.name for p in self.param_contract)) != \
                len(self.param_contract):
            raise PluginAdmissionError(
                "duplicate names in param_contract", code="HI-PLG-001")
        if self.differentiability == "analytic" and not self.provides_forces:
            raise PluginAdmissionError(
                "differentiability='analytic' requires provides_forces "
                "(the oracle verifies the supplied forces against finite "
                "differences)",
                code="HI-PLG-006")
        if self.provides_forces and self.differentiability == "none":
            raise PluginAdmissionError(
                "provides_forces with differentiability='none' is "
                "inconsistent: supplying forces claims differentiability",
                code="HI-PLG-006")
        if self.provides_dudlambda:
            raise PluginAdmissionError(
                "provides_dudlambda is outside admission v0.1 scope "
                "(needs the lambda/steering evaluation path first)",
                code="HI-PLG-006")
        if self.has_external_state:
            raise PluginAdmissionError(
                "has_external_state is outside admission v0.1 scope "
                "(stateful plugins need state custody + replay checks)",
                code="HI-PLG-006")
        return self


# ---------------------------------------------------------------------------
# observable_record (ADR-006, schema 0.2): a multi-field observable plugin.
# PluginDoc above stays byte-identical (its model_dump enters
# declaration_hash; changing it would make every admission report stale).

OBSERVABLE_SCHEMA_VERSION = "0.2"


class PluginOutputDoc(_Doc):
    name: str
    # quantity: finite float with a unit; count: int; flag: bool;
    # text: str. Only quantity carries a unit (ADR-006 decision 2).
    kind: Literal["quantity", "count", "flag", "text"]
    unit: str | None = None
    nullable: bool = False
    description: str = ""

    @model_validator(mode="after")
    def _unit_matches_kind(self) -> "PluginOutputDoc":
        if not self.name:
            raise PluginAdmissionError(
                "output name must be non-empty", code="HI-PLG-001")
        if self.kind == "quantity" and not self.unit:
            raise PluginAdmissionError(
                f"output {self.name!r}: kind='quantity' requires a unit",
                code="HI-PLG-001")
        if self.kind != "quantity" and self.unit is not None:
            raise PluginAdmissionError(
                f"output {self.name!r}: kind={self.kind!r} carries no unit "
                f"(got {self.unit!r})", code="HI-PLG-001")
        return self


class ObservablePluginDoc(_Doc):
    """Observable plugin (ADR-006). Never part of H: there is no
    provides_forces / differentiability / energy_channel /
    displaces_terms / lambda_namespace field (extra=forbid rejects
    them), and the role is fixed to 'observable'.

    Callable contract: entry_point names a factory build(config) -> fn,
    fn(positions, box, params, lambdas) -> Mapping[str, scalar] whose
    keys are exactly the declared output names."""

    schema_version: Literal["0.2"]
    name: str
    kind: Literal["observable_record"]
    entry_point: str
    selection_atoms: tuple[str, ...] = ()
    param_contract: tuple[PluginParamDoc, ...] = ()
    outputs: tuple[PluginOutputDoc, ...]
    # JSON object handed to the factory unchanged (paths and numbers).
    config: dict | None = None

    @property
    def role_in_hamiltonian(self) -> str:
        return "observable"

    @property
    def lambda_namespace(self) -> tuple[str, ...]:
        return ()

    @property
    def displaces_terms(self) -> tuple[str, ...]:
        return ()

    @model_validator(mode="after")
    def _consistency(self) -> "ObservablePluginDoc":
        if not self.name:
            raise PluginAdmissionError(
                "plugin name must be non-empty", code="HI-PLG-001")
        module, sep, attr = self.entry_point.partition(":")
        if not sep or not module or not attr or ":" in attr:
            raise PluginAdmissionError(
                f"entry_point {self.entry_point!r} must be 'module:attr' "
                "or 'path/file.py:attr'",
                code="HI-PLG-001")
        if len(set(p.name for p in self.param_contract)) != \
                len(self.param_contract):
            raise PluginAdmissionError(
                "duplicate names in param_contract", code="HI-PLG-001")
        if not self.outputs:
            raise PluginAdmissionError(
                "observable_record needs at least one output",
                code="HI-PLG-001")
        if len(set(o.name for o in self.outputs)) != len(self.outputs):
            raise PluginAdmissionError(
                "duplicate names in outputs", code="HI-PLG-001")
        return self


# ---------------------------------------------------------------------------
# force_provider (ADR-008, schema 0.3, 2026-12-07): a force module that the
# MOLINK runtime attaches to an OpenMM System (CONTRACT v0.2 §3.7).

FORCE_PROVIDER_SCHEMA_VERSION = "0.3"


def _module_attr(spec: str) -> bool:
    module, sep, attr = spec.partition(":")
    return bool(sep and module and attr and ":" not in attr)


class ForceProviderDoc(_Doc):
    """Declaration of a force_provider module (ADR-008).

    Callable contract: entry_point names a factory build(config) -> fn,
    fn(positions (N, 3) nm, box (3, 3) nm or None) -> (energy kJ/mol,
    forces (N, 3) kJ/mol/nm) of the module's Force(s) ALONE, over the
    whole system. The factory (MOLINK: molink.forces.admission:evaluator)
    builds that Force with the real builder from config, so the object the
    oracle checks is the one the runtime loads."""

    schema_version: Literal["0.3"]
    name: str
    kind: Literal["force_provider"]
    entry_point: str
    # MOLINK manifest adapter.options.builder ("module:attr"); checked
    # against the manifest at admission (static) and before every run.
    builder: str
    energy_unit: Literal["kJ/mol"]
    force_unit: Literal["kJ/mol/nm"]
    position_unit: Literal["nm"]
    periodic: bool
    # Numerical precision of the module's own computation; selects the
    # oracle tolerance policy (double: plugin_oracle_v1; mixed/single:
    # force_provider_gpu_v1, calibrated by measurement).
    precision: Literal["double", "mixed", "single"]
    role_in_hamiltonian: Literal["dynamics", "reweighting", "observable"]
    energy_channel: Literal["electrostatics", "dispersion", "bonded",
                            "bias", "custom"]
    # empty = added on top of the existing terms; non-empty = replaces them
    displaces_terms: tuple[str, ...] = ()
    # Energy reference. Declared, not verified (needs per-model reference
    # energies); a blocking identity field like every declaration field.
    energy_zero: Literal["interaction_only", "includes_reference_energies",
                         "arbitrary"]
    energy_zero_note: str = ""
    # JSON object handed to the factory unchanged (filled by the runtime
    # from the instance; files in it are identity-tracked, ADR-007).
    config: dict | None = None

    @property
    def selection_atoms(self) -> tuple[str, ...]:
        return ()

    @property
    def lambda_namespace(self) -> tuple[str, ...]:
        return ()

    @model_validator(mode="after")
    def _consistency(self) -> "ForceProviderDoc":
        if not self.name:
            raise PluginAdmissionError(
                "plugin name must be non-empty", code="HI-PLG-001")
        for what, spec in (("entry_point", self.entry_point),
                           ("builder", self.builder)):
            if not _module_attr(spec):
                raise PluginAdmissionError(
                    f"{what} {spec!r} must be 'module:attr' or "
                    "'path/file.py:attr'", code="HI-PLG-001")
        if len(set(self.displaces_terms)) != len(self.displaces_terms):
            raise PluginAdmissionError(
                "duplicate names in displaces_terms", code="HI-PLG-001")
        return self
