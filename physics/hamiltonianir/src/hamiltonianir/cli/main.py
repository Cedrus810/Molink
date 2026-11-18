"""hamir CLI (#010): validate / inspect / evaluate / check / reproduce
plus the plugin-chassis admit command (ADR-004).

Exit codes: 0 success, 1 validation failure (or failure NOT reproduced,
or plugin rejected), 2 usage error. All output is deterministic given
inputs + environment (reports contain no timestamps).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.errors import HIRError
from hamiltonianir.hir import load_doc
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.operators import all_operators
from hamiltonianir.runtime.positions import default_positions
from hamiltonianir.serialization import content_hash
from hamiltonianir.validation import build_report, list_rule_ids, run_checks
from hamiltonianir.validation.inject import (
    SignFlipInterpreter,
    inject_unit_defect,
    parse_injection,
)

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def _fail(exc: HIRError) -> "click.ClickException":
    click.echo(f"[{exc.code}] {exc}", err=True)
    sys.exit(EXIT_FAIL)


def _load(path: str) -> tuple[PhysicalSystem, object]:
    try:
        doc = load_doc(path)
        return PhysicalSystem.from_doc(doc), doc
    except HIRError as exc:
        _fail(exc)
        raise AssertionError("unreachable")


def _parse_lambdas(pairs: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in pairs:
        name, sep, value = p.partition("=")
        if not (name and sep):
            raise click.UsageError(f"--lambda expects NAME=VALUE, got {p!r}")
        out[name] = float(value)
    return out


def _parse_params(pairs: tuple[str, ...]) -> dict[str, tuple[float, str]]:
    """--param NAME=VALUE:UNIT, e.g. k=10.0:kJ/mol (units may contain '/'
    but never ':', so split at the LAST colon)."""
    out: dict[str, tuple[float, str]] = {}
    for p in pairs:
        name, sep, rest = p.partition("=")
        value, colon, unit = rest.rpartition(":")
        if not (name and sep and colon and value and unit):
            raise click.UsageError(
                f"--param expects NAME=VALUE:UNIT, got {p!r}")
        try:
            out[name.strip()] = (float(value), unit)
        except ValueError:
            raise click.UsageError(
                f"--param value must be a float, got {p!r}") from None
    return out


def _system_box(doc) -> tuple[float, float, float] | None:
    if doc.boundary.type != "periodic":
        return None
    return tuple(float(v) for v, _ in doc.boundary.box_lengths)


def _load_positions(path: str | None, system: PhysicalSystem, seed: int):
    if path is None:
        return default_positions(system, seed=seed)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(data, dtype=np.float64)


@click.group()
def cli() -> None:
    """HamiltonianIR M0 command line interface."""


@cli.command()
@click.argument("system_file", type=click.Path(exists=True))
def validate(system_file: str) -> None:
    """Parse and validate an IR document; print its content hash."""
    system, doc = _load(system_file)
    click.echo(f"OK  {system.name}")
    click.echo(f"ir_hash  {content_hash(doc)}")
    click.echo(f"particles  {len(system.particles)}  "
               f"terms  {len(system.terms)}  boundary  {system.boundary.mode}")


@cli.command()
@click.argument("system_file", type=click.Path(exists=True))
@click.option("--show-units", is_flag=True, default=False)
@click.option("--show-energy-terms", is_flag=True, default=False)
def inspect(system_file: str, show_units: bool, show_energy_terms: bool) -> None:
    """Show the canonical form: particle order, topology, boundary, terms."""
    system, doc = _load(system_file)
    click.echo(f"name: {system.name}")
    click.echo(f"ir_hash: {content_hash(doc)}")
    click.echo("particles (canonical order = positions row order):")
    for i, pid in enumerate(system.particles.ids):
        click.echo(f"  [{i}] {pid:>8}  m={system.particles.masses_u[i]:.6f} u"
                   f"  q={system.particles.charges_e[i]:+.6f} e")
    if system.topology.bonds:
        click.echo("bonds: " + ", ".join(f"{a}-{b}"
                                         for a, b in system.topology.bonds))
    box = system.boundary.box_nm
    click.echo(f"boundary: {system.boundary.mode}"
               + (f"  box_nm={box}" if box else ""))
    for lp in sorted(system.lambda_parameters.values(), key=lambda p: p.name):
        click.echo(f"lambda: {lp.name} in [{lp.lower}, {lp.upper}]")
    if show_units:
        from hamiltonianir.units import CANONICAL_UNITS
        click.echo("units: " + "  ".join(f"{k}={v}"
                                         for k, v in CANONICAL_UNITS.items()))
    if show_energy_terms:
        ops = all_operators()
        for t in system.terms:
            op = ops[t.operator]
            click.echo(f"term {t.name!r} [{t.operator}]  "
                       f"selection={t.selection.kind}")
            click.echo(f"  expr: {op.expression}")
            click.echo(f"  differentiability: {op.differentiability}")


@cli.command()
@click.argument("declaration_file", type=click.Path(exists=True))
@click.argument("system_file", type=click.Path(exists=True))
@click.option("--positions", type=click.Path(exists=True), default=None,
              help="JSON array of [N][3] coordinates in nm")
@click.option("--seed", type=int, default=0)
@click.option("--param", "param_pairs", multiple=True,
              help="NAME=VALUE:UNIT, e.g. k=10.0:kJ/mol")
@click.option("--lambda", "lambda_pairs", multiple=True, help="NAME=VALUE")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="print the full machine-readable admission report")
def admit(declaration_file: str, system_file: str, positions: str | None,
          seed: int, param_pairs: tuple[str, ...],
          lambda_pairs: tuple[str, ...], as_json: bool) -> None:
    """Admit a plugin declaration against a system; exit 1 on rejection."""
    from hamiltonianir.plugins import admit_plugin, parse_declaration
    decl_data = json.loads(Path(declaration_file).read_text(encoding="utf-8"))
    system, doc = _load(system_file)
    pos = _load_positions(positions, system, seed)
    params = _parse_params(param_pairs)
    lambdas = _parse_lambdas(lambda_pairs)
    try:
        decl = parse_declaration(decl_data)
        report = admit_plugin(decl, doc, pos, params, box=_system_box(doc),
                              lambdas=lambdas or None)
    except HIRError as exc:
        _fail(exc)
    if as_json:
        click.echo(report.to_json())
    else:
        click.echo(f"plugin: {report.plugin_name}  verdict: "
                   f"{report.verdict}  (stage: {report.stage_reached})")
        for f in report.findings:
            mark = {"pass": "ok  ", "fail": "FAIL",
                    "not_applicable": "n/a "}[f.status]
            code = f" [{f.code}]" if f.code else ""
            click.echo(f"{mark} [{f.stage}] {f.check}{code}"
                       + (f"  ({f.message})" if f.message else ""))
    sys.exit(EXIT_OK if report.verdict == "admitted" else EXIT_FAIL)


@cli.command()
@click.argument("system_file", type=click.Path(exists=True))
@click.option("--backend", type=click.Choice(["numpy"]), default="numpy")
@click.option("--observables", default="energy,forces,dudlambda",
              help="comma-separated: energy,forces,dudlambda")
@click.option("--positions", type=click.Path(exists=True), default=None,
              help="JSON array of [N][3] coordinates in nm")
@click.option("--seed", type=int, default=0,
              help="seed for default positions when --positions is absent")
@click.option("--lambda", "lambda_pairs", multiple=True, help="NAME=VALUE")
@click.option("--plugin", "plugin_file", type=click.Path(exists=True),
              default=None,
              help="plugin declaration JSON; admitted and evaluated as a "
                   "term of the system (displacement and role honored)")
@click.option("--plugin-param", "plugin_param_pairs", multiple=True,
              help="NAME=VALUE:UNIT for the plugin contract")
def evaluate(system_file: str, backend: str, observables: str,
             positions: str | None, seed: int, lambda_pairs: tuple[str, ...],
             plugin_file: str | None,
             plugin_param_pairs: tuple[str, ...]) -> None:
    """Evaluate energy/forces/dU-d-lambda with the reference backend."""
    system, doc = _load(system_file)
    obs = [o.strip() for o in observables.split(",") if o.strip()]
    pos = _load_positions(positions, system, seed)
    lambdas = _parse_lambdas(lambda_pairs)

    from hamiltonianir.plugins import (admit_plugin, evaluate_with_plugins,
                                       parse_declaration)
    plugin_spec = None
    if plugin_file is not None:
        try:
            decl = parse_declaration(
                json.loads(Path(plugin_file).read_text(encoding="utf-8")))
            plugin_params = _parse_params(plugin_param_pairs)
            admission = admit_plugin(decl, doc, pos, plugin_params,
                                     box=_system_box(doc),
                                     lambdas=lambdas or None)
            if admission.verdict != "admitted":
                for f in admission.findings:
                    if f.status == "fail":
                        code = f" [{f.code}]" if f.code else ""
                        click.echo(f"FAIL [{f.stage}] {f.check}{code} "
                                   f"({f.message})", err=True)
                sys.exit(EXIT_FAIL)
            plugin_spec = (decl, admission, plugin_params)
        except HIRError as exc:
            _fail(exc)

    try:
        if plugin_spec is not None:
            ev = evaluate_with_plugins(doc, pos, [plugin_spec],
                                       lambdas=lambdas)
            rep = ev.report
        else:
            rep = NumPyReferenceInterpreter(system).evaluate(pos, lambdas)
    except HIRError as exc:
        _fail(exc)
    out = {"lambdas": rep.lambdas}
    if plugin_spec is not None:
        out["plugin"] = {
            "name": plugin_spec[0].name,
            "displaced_terms": list(ev.displaced_terms),
            "observable_terms": list(ev.observable_terms),
        }
    if "energy" in obs:
        out["total_energy"] = rep.total_energy
        out["term_energies"] = {t.name: t.energy for t in rep.terms}
    if "forces" in obs:
        out["forces"] = rep.forces.tolist()
    if "dudlambda" in obs:
        out["dudlambda"] = {t.name: t.dudlambda for t in rep.terms
                            if t.dudlambda is not None}
    click.echo(json.dumps(out, indent=2, sort_keys=True))


def _run_check(system_file: str, positions: str | None, seed: int,
               lambda_pairs: tuple[str, ...], rules: str,
               inject_defect: str | None):
    system, doc = _load(system_file)
    pos = _load_positions(positions, system, seed)
    lambdas = _parse_lambdas(lambda_pairs)
    rule_ids = None if rules == "all" else [r.strip() for r in
                                            rules.split(",") if r.strip()]
    interpreter = None
    if inject_defect:
        spec = parse_injection(inject_defect)
        if spec[0] == "sign_flip":
            interpreter = SignFlipInterpreter(
                NumPyReferenceInterpreter(system), spec[1])
        else:
            system = inject_unit_defect(system, spec[1], spec[2])
    try:
        outcomes = run_checks(system, pos, lambdas, rule_ids=rule_ids,
                              interpreter=interpreter)
    except HIRError as exc:
        _fail(exc)
    return system, doc, pos, lambdas, outcomes, inject_defect


@cli.command()
@click.argument("system_file", type=click.Path(exists=True))
@click.option("--positions", type=click.Path(exists=True), default=None)
@click.option("--seed", type=int, default=0)
@click.option("--lambda", "lambda_pairs", multiple=True)
@click.option("--rules", default="all",
              help=f"comma list from {list_rule_ids()} or 'all'")
@click.option("--inject-defect", default=None,
              help="sign_flip:TERM or unit_dim:PARAM=UNIT (diagnostics)")
@click.option("--out-dir", type=click.Path(), default=None,
              help="write report.json + reproducers here on failure")
def check(system_file: str, positions: str | None, seed: int,
          lambda_pairs: tuple[str, ...], rules: str, inject_defect: str | None,
          out_dir: str | None) -> None:
    """Run validation rules; exit 1 on any failure."""
    system, doc, pos, lambdas, outcomes, injected = _run_check(
        system_file, positions, seed, lambda_pairs, rules, inject_defect)
    report = build_report(doc, outcomes)
    for o in outcomes:
        mark = {"pass": "ok  ", "fail": "FAIL", "not_applicable": "n/a "}[o.status]
        click.echo(f"{mark} {o.rule}"
                   + (f"  ({o.message})" if o.message else ""))
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        failing = [o for o in outcomes if o.status == "fail"]
        for i, o in enumerate(failing, start=1):
            repro = {
                "schema_version": "0.1",
                "system_file": str(Path(system_file).resolve()),
                "system_hash": report["physical_ir_hash"],
                "positions": pos.tolist(),
                "lambdas": lambdas,
                "rules": [o.rule],
                "inject_defect": injected,
                "expected_failure": {"rule": o.rule},
            }
            (out / f"reproducer_{i:04d}.json").write_text(
                json.dumps(repro, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
        click.echo(f"evidence written to {out}")
    if any(o.status == "fail" for o in outcomes):
        sys.exit(EXIT_FAIL)


@cli.command()
@click.argument("reproducer", type=click.Path(exists=True))
def reproduce(reproducer: str) -> None:
    """Re-run a failure reproducer; exit 0 iff the failure still occurs."""
    spec = json.loads(Path(reproducer).read_text(encoding="utf-8"))
    system, doc = _load(spec["system_file"])
    current_hash = content_hash(doc)
    if current_hash != spec.get("system_hash"):
        click.echo("system file hash changed since the reproducer was "
                   "written; results may differ", err=True)
    pos = np.asarray(spec["positions"], dtype=np.float64)
    inject = spec.get("inject_defect")
    interpreter = None
    if inject:
        parsed = parse_injection(inject)
        if parsed[0] == "sign_flip":
            interpreter = SignFlipInterpreter(
                NumPyReferenceInterpreter(system), parsed[1])
        else:
            system = inject_unit_defect(system, parsed[1], parsed[2])
    outcomes = run_checks(system, pos, spec.get("lambdas", {}),
                          rule_ids=spec.get("rules"),
                          interpreter=interpreter)
    expected = {c["rule"] for c in [spec["expected_failure"]]} \
        if isinstance(spec.get("expected_failure"), dict) else set()
    reproduced = False
    for o in outcomes:
        mark = {"pass": "ok  ", "fail": "FAIL",
                "not_applicable": "n/a "}[o.status]
        click.echo(f"{mark} {o.rule}")
        if o.rule in expected and o.status == "fail":
            reproduced = True
    click.echo("reproduced" if reproduced else
               "NOT reproduced (failure no longer occurs)")
    sys.exit(EXIT_OK if reproduced else EXIT_FAIL)


if __name__ == "__main__":
    cli()
