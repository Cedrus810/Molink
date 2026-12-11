"""Declaration-level admission checks: no plugin code is executed here
(ADR-004 stage 2). Inputs are the PluginDoc, the target system document
and the supplied parameter values. Findings are plain data
(validation/base.py idiom); admission.py assembles them into a report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hamiltonianir.errors import PluginAdmissionError, UnitError
from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.plugins.schema import PluginDoc
from hamiltonianir.units import (assert_compatible, canonical_for_dimension,
                                 dimension_key)


@dataclass(frozen=True)
class AdmissionFinding:
    stage: str          # "static" | "oracle"
    check: str
    status: str         # "pass" | "fail" | "not_applicable"
    code: str | None = None
    message: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict:
        return {
            "stage": self.stage,
            "check": self.check,
            "status": self.status,
            "code": self.code,
            "message": self.message,
            "metrics": self.metrics,
        }


def term_atom_ids(system: PhysicalSystemDoc, term) -> set[str]:
    """Particle ids a system energy term can touch (declaration level)."""
    sel = term.selection
    if sel.kind == "all_pairs":
        return {p.id for p in system.particles}
    if sel.kind == "pair_list":
        return {a for pair in sel.pairs for a in pair}
    if sel.kind == "atom_list":
        return set(sel.atoms)
    if sel.kind == "topology_bonds":
        return {a for b in system.topology.bonds for a in (b.a, b.b)}
    return set()


def _finding(check: str, ok: bool, *, code: str | None = None,
             message: str = "", metrics: dict | None = None) -> AdmissionFinding:
    return AdmissionFinding(
        stage="static", check=check,
        status="pass" if ok else "fail",
        code=None if ok else code, message=message,
        metrics=metrics or {})


def bind_params(decl: PluginDoc,
                param_values: dict[str, tuple[float, str]]) -> dict[str, float]:
    """Convert supplied (value, unit) pairs into canonical floats per the
    declared contract. Raises PluginAdmissionError on mismatch."""
    contract = {p.name: p.unit for p in decl.param_contract}
    supplied = set(param_values)
    if supplied != set(contract):
        missing = sorted(set(contract) - supplied)
        unknown = sorted(supplied - set(contract))
        raise PluginAdmissionError(
            f"supplied parameters do not match the contract of plugin "
            f"{decl.name!r}: missing={missing}, unknown={unknown}",
            code="HI-PLG-006")
    out: dict[str, float] = {}
    for name, unit in contract.items():
        value, value_unit = param_values[name]
        assert_compatible(
            value_unit, unit,
            what=f"plugin {decl.name!r} parameter {name!r}")
        out[name] = convert_to_canonical(value, value_unit)
    return out


def convert_to_canonical(value: float, unit: str) -> float:
    from hamiltonianir.units import convert
    return convert(value, unit, canonical_for_dimension(dimension_key(unit)))


def run_static_checks(decl: PluginDoc, system: PhysicalSystemDoc,
                      param_values: dict[str, tuple[float, str]],
                      ) -> tuple[list[AdmissionFinding], dict[str, float] | None]:
    """Run every static check (no short-circuit: collect all failures).

    Returns (findings, bound_params); bound_params is None if binding
    failed, in which case the pipeline stops before the oracle.
    """
    findings: list[AdmissionFinding] = []
    particle_ids = {p.id for p in system.particles}
    term_names = [t.name for t in system.energy_terms]
    lambda_names = {lp.name for lp in system.lambda_parameters}

    # selection resolves against the system id space
    unknown = sorted(set(decl.selection_atoms) - particle_ids)
    findings.append(_finding(
        "selection_resolves", not unknown,
        code="HI-REF-003",
        message="" if not unknown else
        f"selection references unknown particle ids {unknown}"))

    # the admitted plugin becomes a term; its name must be free
    findings.append(_finding(
        "name_not_taken", decl.name not in term_names,
        code="HI-REF-006",
        message="" if decl.name not in term_names else
        f"plugin name {decl.name!r} collides with an existing term name"))

    # lambda namespace must exist in the system
    unknown_lambda = sorted(set(decl.lambda_namespace) - lambda_names)
    findings.append(_finding(
        "lambda_namespace_resolves", not unknown_lambda,
        code="HI-PLG-002",
        message="" if not unknown_lambda else
        f"lambda_namespace references unknown lambda parameters "
        f"{unknown_lambda}"))

    # contract units parse AND map to a canonical kind (v0.1 policy:
    # composite dimensions like kJ/mol/nm**2 are rejected — they need a
    # derived-canonical policy decision first)
    units_ok, bad_units = True, []
    unit_codes = []
    for p in decl.param_contract:
        try:
            canonical_for_dimension(dimension_key(p.unit))
        except UnitError as exc:
            units_ok = False
            bad_units.append(f"{p.name}: {exc}")
            unit_codes.append(getattr(exc, "code", "HI-UNT-002"))
    findings.append(_finding(
        "param_contract_units", units_ok,
        code=unit_codes[0] if unit_codes else None,
        message="; ".join(bad_units)))

    # bind the supplied parameter values (canonical conversion)
    bound: dict[str, float] | None
    try:
        bound = bind_params(decl, param_values)
        findings.append(_finding("param_binding", True))
    except Exception as exc:  # noqa: BLE001 — reported as a finding
        bound = None
        findings.append(_finding(
            "param_binding", False,
            code=getattr(exc, "code", "HI-PLG-006"),
            message=str(exc)))

    # "computed exactly once" audit (ADR-004): an electrostatics claim
    # must displace every coulomb term it overlaps, and displacement
    # targets must exist. Bias/custom channels are additive by
    # declaration and are not audited against existing terms.
    displaced = set(decl.displaces_terms)
    unknown_displaced = sorted(displaced - set(term_names))
    findings.append(_finding(
        "displaced_terms_exist", not unknown_displaced,
        code="HI-PLG-003",
        message="" if not unknown_displaced else
        f"displaces_terms references unknown term names {unknown_displaced}"))

    if decl.energy_channel == "electrostatics":
        decl_atoms = set(decl.selection_atoms) or particle_ids
        coulomb = [t for t in system.energy_terms
                   if t.operator == "coulomb_direct"]
        overlapping = [t.name for t in coulomb
                       if term_atom_ids(system, t) & decl_atoms]
        complete = set(overlapping) <= displaced
        findings.append(_finding(
            "electrostatics_single_count", complete,
            code="HI-PLG-003",
            message="" if complete else
            f"energy_channel='electrostatics' overlaps coulomb terms "
            f"{sorted(overlapping)} but displaces_terms="
            f"{sorted(displaced)} does not cover them; electrostatic "
            "coupling must be computed exactly once"))
    else:
        findings.append(AdmissionFinding(
            stage="static", check="electrostatics_single_count",
            status="not_applicable",
            message=f"energy_channel={decl.energy_channel!r} is additive "
                    "by declaration"))

    return findings, bound


# ---------------------------------------------------------------------------
# observable_record (ADR-006 decision 4)

_RUNTIME_UNITLESS = {"count": "1", "flag": "bool"}


def _same_unit(a: str, b: str) -> bool:
    """True iff both parse, share a dimensionality and convert 1:1
    (e.g. 'angstrom**2' vs 'A^2' is False: pint reads 'A' as ampere)."""
    from hamiltonianir.units import convert, parse_unit
    try:
        parse_unit(a), parse_unit(b)
        if dimension_key(a) != dimension_key(b):
            return False
        return convert(1.0, a, b) == 1.0
    except UnitError:
        return False


def run_observable_static_checks(
        decl, system: PhysicalSystemDoc,
        param_values: dict[str, tuple[float, str]], *,
        molink_fields: dict[str, Any] | None = None,
        runtime_columns: tuple[str, ...] = (),
) -> tuple[list[AdmissionFinding], dict[str, float] | None]:
    """Static checks of an ObservablePluginDoc (no plugin code runs).

    molink_fields: the MOLINK manifest's outputs.records.fields
    ({name: unit}) of the same plugin; runtime_columns: declared outputs
    the MOLINK runtime writes as its own columns (e.g. 'flag'), excluded
    from the comparison. None -> the consistency check is
    not_applicable (recorded, not counted as a pass)."""
    findings: list[AdmissionFinding] = []
    particle_ids = {p.id for p in system.particles}
    term_names = [t.name for t in system.energy_terms]

    unknown = sorted(set(decl.selection_atoms) - particle_ids)
    findings.append(_finding(
        "selection_resolves", not unknown, code="HI-REF-003",
        message="" if not unknown else
        f"selection references unknown particle ids {unknown}"))
    findings.append(_finding(
        "name_not_taken", decl.name not in term_names, code="HI-REF-006",
        message="" if decl.name not in term_names else
        f"plugin name {decl.name!r} collides with an existing term name"))

    units_ok, bad_units, unit_codes = True, [], []
    for p in decl.param_contract:
        try:
            canonical_for_dimension(dimension_key(p.unit))
        except UnitError as exc:
            units_ok = False
            bad_units.append(f"{p.name}: {exc}")
            unit_codes.append(getattr(exc, "code", "HI-UNT-002"))
    findings.append(_finding(
        "param_contract_units", units_ok,
        code=unit_codes[0] if unit_codes else None,
        message="; ".join(bad_units)))

    bound: dict[str, float] | None
    try:
        bound = bind_params(decl, param_values)
        findings.append(_finding("param_binding", True))
    except Exception as exc:  # noqa: BLE001 — reported as a finding
        bound = None
        findings.append(_finding(
            "param_binding", False,
            code=getattr(exc, "code", "HI-PLG-006"), message=str(exc)))

    # output units parse (only 'quantity' carries one; ADR-006 decision 2)
    from hamiltonianir.units import parse_unit
    bad = []
    for o in decl.outputs:
        if o.kind == "quantity":
            try:
                parse_unit(o.unit)
            except UnitError as exc:
                bad.append(f"{o.name}: {exc}")
    findings.append(_finding(
        "output_units_parse", not bad, code="HI-UNT-002",
        message="; ".join(bad)))

    # consistency with the MOLINK manifest (ADR-006 decision 4)
    if molink_fields is None:
        findings.append(AdmissionFinding(
            stage="static", check="molink_manifest_consistency",
            status="not_applicable",
            message="no MOLINK manifest fields supplied"))
    else:
        declared = {o.name: o for o in decl.outputs
                    if o.name not in set(runtime_columns)}
        missing = sorted(set(declared) - set(molink_fields))
        extra = sorted(set(molink_fields) - set(declared))
        findings.append(_finding(
            "molink_manifest_fields", not missing and not extra,
            code="HI-PLG-006",
            message="" if not missing and not extra else
            f"declared outputs and MOLINK outputs.records.fields differ: "
            f"only declared {missing}, only in manifest {extra}"))
        mismatched = []
        for name in sorted(set(declared) & set(molink_fields)):
            o, mu = declared[name], str(molink_fields[name])
            if o.kind == "quantity":
                if not _same_unit(o.unit, mu):
                    mismatched.append(f"{name}: declared {o.unit!r}, "
                                      f"manifest {mu!r}")
            elif o.kind in _RUNTIME_UNITLESS and \
                    mu != _RUNTIME_UNITLESS[o.kind]:
                mismatched.append(f"{name}: kind {o.kind!r} expects "
                                  f"manifest unit "
                                  f"{_RUNTIME_UNITLESS[o.kind]!r}, got {mu!r}")
        findings.append(_finding(
            "molink_manifest_units", not mismatched, code="HI-UNT-001",
            message="; ".join(mismatched)))
    return findings, bound


# ---------------------------------------------------------------------------
# force_provider (ADR-008, 2026-12-07)

_MANIFEST_UNITS = (("energy_units", "energy_unit"),
                   ("force_units", "force_unit"),
                   ("position_units", "position_unit"))


def run_force_static_checks(
        decl, system: PhysicalSystemDoc, *,
        molink_manifest: dict[str, Any] | None = None,
) -> tuple[list[AdmissionFinding], dict[str, float]]:
    """Static checks of a ForceProviderDoc (no plugin code runs).

    molink_manifest: the MOLINK manifest of the module (kind, physics,
    adapter). None -> the consistency checks are not_applicable (recorded,
    not counted as a pass)."""
    findings: list[AdmissionFinding] = []
    particle_ids = {p.id for p in system.particles}
    term_names = [t.name for t in system.energy_terms]

    findings.append(_finding(
        "name_not_taken", decl.name not in term_names, code="HI-REF-006",
        message="" if decl.name not in term_names else
        f"plugin name {decl.name!r} collides with an existing term name"))

    sys_periodic = system.boundary.type == "periodic"
    findings.append(_finding(
        "periodicity_matches_system", decl.periodic == sys_periodic,
        code="HI-SEM-001",
        message="" if decl.periodic == sys_periodic else
        f"declaration periodic={decl.periodic} but the system boundary is "
        f"{system.boundary.type!r}"))

    # additive (displaces nothing) or replacement of named existing terms;
    # electrostatics computed exactly once (ADR-004 audit, all particles)
    displaced = set(decl.displaces_terms)
    unknown_displaced = sorted(displaced - set(term_names))
    findings.append(_finding(
        "displaced_terms_exist", not unknown_displaced, code="HI-PLG-003",
        message="" if not unknown_displaced else
        f"displaces_terms references unknown term names {unknown_displaced}"))
    if decl.energy_channel == "electrostatics":
        overlapping = [t.name for t in system.energy_terms
                       if t.operator in ("coulomb_direct",
                                         "nonbonded_lb_nocutoff")
                       and term_atom_ids(system, t) & particle_ids]
        complete = set(overlapping) <= displaced
        findings.append(_finding(
            "electrostatics_single_count", complete, code="HI-PLG-003",
            message="" if complete else
            f"energy_channel='electrostatics' overlaps terms "
            f"{sorted(overlapping)} but displaces_terms={sorted(displaced)} "
            "does not cover them; electrostatic coupling must be computed "
            "exactly once"))
    else:
        findings.append(AdmissionFinding(
            stage="static", check="electrostatics_single_count",
            status="not_applicable",
            message=f"energy_channel={decl.energy_channel!r}"))

    if molink_manifest is None:
        findings.append(AdmissionFinding(
            stage="static", check="molink_manifest_consistency",
            status="not_applicable",
            message="no MOLINK manifest supplied"))
        return findings, {}
    m = molink_manifest
    adapter = m.get("adapter") or {}
    builder = (adapter.get("options") or {}).get("builder")
    problems = []
    if m.get("kind") != "force_provider":
        problems.append(f"manifest kind {m.get('kind')!r} != 'force_provider'")
    if adapter.get("type") != "openmm_force":
        problems.append(f"manifest adapter.type {adapter.get('type')!r} != "
                        "'openmm_force'")
    if builder != decl.builder:
        problems.append(f"manifest builder {builder!r} != declared "
                        f"{decl.builder!r}")
    findings.append(_finding(
        "molink_manifest_builder", not problems, code="HI-PLG-006",
        message="; ".join(problems)))
    phys = m.get("physics") or {}
    bad = [f"{mk}: manifest {phys.get(mk)!r}, declared {getattr(decl, dk)!r}"
           for mk, dk in _MANIFEST_UNITS
           if not _same_unit(str(phys.get(mk)), getattr(decl, dk))]
    if phys.get("force_semantics") != "conservative_gradient":
        bad.append(f"force_semantics {phys.get('force_semantics')!r} != "
                   "'conservative_gradient' (forces are checked as -grad U)")
    findings.append(_finding(
        "molink_manifest_units", not bad, code="HI-UNT-001",
        message="; ".join(bad)))
    return findings, {}
