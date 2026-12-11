"""Plugin admission pipeline (ADR-004).

    declaration -> static checks (no code runs) -> black-box oracle
                -> verdict + machine-readable report

Rejection is a first-class outcome: a declaration that is incomplete or
fails a check is REJECTED with a stable code — never silently
approximated, never partially admitted. Reports carry no timestamps:
identical environment + inputs give byte-identical reports.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
from pydantic import ValidationError

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.plugins.oracle import (
    force_policy,
    run_force_oracle_checks,
    run_observable_oracle_checks,
    run_oracle_checks,
)
from hamiltonianir.plugins.schema import (
    FORCE_PROVIDER_SCHEMA_VERSION,
    OBSERVABLE_SCHEMA_VERSION,
    PLUGIN_SCHEMA_VERSION,
    ForceProviderDoc,
    ObservablePluginDoc,
    PluginDoc,
)
from hamiltonianir.plugins.static_checks import (
    AdmissionFinding,
    run_force_static_checks,
    run_observable_static_checks,
    run_static_checks,
)
from hamiltonianir.serialization.hashing import canonical_json, content_hash

_POLICIES = ("float64",)  # admission v0.1 evaluates only in canonical f64


def parse_declaration(data: Mapping[str, Any]) -> PluginDoc | ObservablePluginDoc:
    """Build a PluginDoc (kind energy_term, schema 0.1) or an
    ObservablePluginDoc (kind observable_record, schema 0.2, ADR-006) from
    raw dict/YAML data, wrapping pydantic validation errors in the stable
    HI-PLG-001 code."""
    if dict(data).get("kind") == "force_provider":  # ADR-008
        try:
            fp = ForceProviderDoc.model_validate(dict(data))
        except ValidationError as exc:
            raise PluginAdmissionError(
                f"plugin declaration failed schema validation: {exc}",
                code="HI-PLG-001") from exc
        if fp.schema_version != FORCE_PROVIDER_SCHEMA_VERSION:
            raise PluginAdmissionError(
                f"unsupported plugin schema_version {fp.schema_version!r}",
                code="HI-PLG-001")
        return fp
    if dict(data).get("kind") == "observable_record":
        try:
            obs = ObservablePluginDoc.model_validate(dict(data))
        except ValidationError as exc:
            raise PluginAdmissionError(
                f"plugin declaration failed schema validation: {exc}",
                code="HI-PLG-001") from exc
        if obs.schema_version != OBSERVABLE_SCHEMA_VERSION:
            raise PluginAdmissionError(
                f"unsupported plugin schema_version {obs.schema_version!r}",
                code="HI-PLG-001")
        return obs
    try:
        doc = PluginDoc.model_validate(dict(data))
    except ValidationError as exc:
        raise PluginAdmissionError(
            f"plugin declaration failed schema validation: {exc}",
            code="HI-PLG-001") from exc
    if doc.schema_version != PLUGIN_SCHEMA_VERSION:
        raise PluginAdmissionError(
            f"unsupported plugin schema_version {doc.schema_version!r}",
            code="HI-PLG-001")
    return doc


class AdmissionReport:
    """Machine-readable admission verdict. Frozen data, strict JSON."""

    def __init__(self, *, plugin_name: str, verdict: str, stage_reached: str,
                 declaration_hash: str, system_hash: str,
                 findings: tuple[AdmissionFinding, ...],
                 tolerance_policy_id: str | None,
                 measured: dict | None = None) -> None:
        self.plugin_name = plugin_name
        self.verdict = verdict
        self.stage_reached = stage_reached
        self.declaration_hash = declaration_hash
        self.system_hash = system_hash
        self.findings = findings
        self.tolerance_policy_id = tolerance_policy_id
        self.measured = measured or {}

    def to_json_dict(self) -> dict:
        def _safe(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: _safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_safe(v) for v in value]
            if isinstance(value, (float, np.floating)) and \
                    not np.isfinite(value):
                return repr(float(value))
            return value

        return _safe({
            "plugin_name": self.plugin_name,
            "verdict": self.verdict,
            "stage_reached": self.stage_reached,
            "declaration_hash": self.declaration_hash,
            "system_hash": self.system_hash,
            "findings": [f.to_json_dict() for f in self.findings],
            "tolerance_policy_id": self.tolerance_policy_id,
            "measured": self.measured,
        })

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_json_dict(), indent=indent,
                          allow_nan=False)

    @property
    def rejected_codes(self) -> tuple[str, ...]:
        return tuple(f.code for f in self.findings
                     if f.status == "fail" and f.code)


def declaration_hash(decl: PluginDoc | ObservablePluginDoc) -> str:
    import hashlib
    return hashlib.sha256(
        canonical_json(decl.model_dump(mode="json")).encode("utf-8")
    ).hexdigest()


def tolerance_policy_id(decl) -> str:
    """Policy the oracle uses for this declaration (also the registry's
    blocking identity field)."""
    if isinstance(decl, ForceProviderDoc):
        return force_policy(decl)["policy_id"]
    return "plugin_oracle_v1"


def admit_force_provider(decl: ForceProviderDoc, system: PhysicalSystemDoc,
                         positions: np.ndarray, *, box=None,
                         molink_manifest: Mapping[str, Any] | None = None,
                         ) -> AdmissionReport:
    """Admission of a force_provider (ADR-008): schema (parse_declaration)
    -> static checks -> oracle through the declared evaluator factory.
    Never raises for a rejected module; HI-EVL-001 for bad positions."""
    positions = np.asarray(positions, dtype=np.float64)
    n = len(system.particles)
    if positions.shape != (n, 3) or not np.all(np.isfinite(positions)):
        raise PluginAdmissionError(
            f"positions must be finite ({n}, 3), got {positions.shape}",
            code="HI-EVL-001")
    findings, _ = run_force_static_checks(
        decl, system, molink_manifest=None if molink_manifest is None
        else dict(molink_manifest))
    common = dict(plugin_name=decl.name, declaration_hash=declaration_hash(decl),
                  system_hash=content_hash(system),
                  tolerance_policy_id=tolerance_policy_id(decl))
    if any(f.status == "fail" for f in findings):
        return AdmissionReport(verdict="rejected", stage_reached="static",
                               findings=tuple(findings), **common)
    oracle_findings, measured = run_force_oracle_checks(
        decl, system, positions, box=box)
    findings.extend(oracle_findings)
    verdict = "rejected" if any(f.status == "fail" for f in findings) \
        else "admitted"
    return AdmissionReport(verdict=verdict, stage_reached="oracle",
                           findings=tuple(findings), measured=measured,
                           **common)


def admit_plugin(decl: PluginDoc | ObservablePluginDoc,
                 system: PhysicalSystemDoc,
                 positions: np.ndarray,
                 param_values: Mapping[str, tuple[float, str]],
                 *, box=None, lambdas=None,
                 molink_fields: Mapping[str, Any] | None = None,
                 runtime_columns: tuple[str, ...] = ()) -> AdmissionReport:
    """Run the full admission pipeline. Never raises for a rejected
    plugin — rejection is reported. Raises HIRError only for caller
    errors (bad positions shape, etc.).

    molink_fields / runtime_columns apply to observable_record only
    (ADR-006 decision 4: consistency with the MOLINK manifest)."""
    positions = np.asarray(positions, dtype=np.float64)
    n = len(system.particles)
    if positions.shape != (n, 3):
        raise PluginAdmissionError(
            f"positions shape {positions.shape} != ({n}, 3) for system "
            f"with {n} particles", code="HI-EVL-001")
    if not np.all(np.isfinite(positions)):
        raise PluginAdmissionError(
            "positions contain non-finite values", code="HI-EVL-001")

    if isinstance(decl, ForceProviderDoc):
        raise PluginAdmissionError(
            "force_provider declarations are admitted with "
            "admit_force_provider (ADR-008)", code="HI-PLG-006")
    observable = isinstance(decl, ObservablePluginDoc)
    if observable:
        findings, bound = run_observable_static_checks(
            decl, system, dict(param_values),
            molink_fields=None if molink_fields is None
            else dict(molink_fields),
            runtime_columns=tuple(runtime_columns))
    elif molink_fields is not None or runtime_columns:
        raise PluginAdmissionError(
            "molink_fields / runtime_columns apply to observable_record "
            "plugins only", code="HI-PLG-006")
    else:
        findings, bound = run_static_checks(decl, system, dict(param_values))
    sys_hash = content_hash(system)
    d_hash = declaration_hash(decl)
    policy_id = "plugin_oracle_v1"

    if any(f.status == "fail" for f in findings):
        return AdmissionReport(
            plugin_name=decl.name, verdict="rejected",
            stage_reached="static", declaration_hash=d_hash,
            system_hash=sys_hash, findings=tuple(findings),
            tolerance_policy_id=policy_id)

    run = run_observable_oracle_checks if observable else run_oracle_checks
    oracle_findings, measured = run(
        decl, system, positions, bound or {}, box=box, lambdas=lambdas)
    findings.extend(oracle_findings)

    if any(f.status == "fail" for f in findings):
        return AdmissionReport(
            plugin_name=decl.name, verdict="rejected",
            stage_reached="oracle", declaration_hash=d_hash,
            system_hash=sys_hash, findings=tuple(findings),
            tolerance_policy_id=policy_id, measured=measured)

    return AdmissionReport(
        plugin_name=decl.name, verdict="admitted",
        stage_reached="oracle", declaration_hash=d_hash,
        system_hash=sys_hash, findings=tuple(findings),
        tolerance_policy_id=policy_id, measured=measured)
