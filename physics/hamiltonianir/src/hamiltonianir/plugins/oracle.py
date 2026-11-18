"""Black-box behavioral oracle for plugin admission (ADR-004 stage 3).

The plugin callable is executed as an OPAQUE function and checked against
its own declaration: determinism, finiteness, F = -grad U consistency
(five-point FD, derivatives.finitediff), translation invariance. The
oracle — not the plugin author — owns the reference procedures and the
thresholds (tolerance_policies/plugin_oracle_v1.json).

The callable contract is fixed:
    fn(positions, box, params, lambdas) -> float | (float, forces)
with `positions` restricted to the declared selection's rows (canonical
order, nm). Translation invariance is REQUIRED: an energy term may not
anchor to absolute lab-frame coordinates (a boundary-anchored term needs
its own declaration semantics, future work).

v0.1 hardening note: the callable runs in-process. Subprocess/cgroup
isolation is a recorded next step, not a claimed feature (ADR-004).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Callable

import numpy as np

from hamiltonianir.derivatives import fd_gradient, scaled_residual
from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.plugins.schema import PluginDoc
from hamiltonianir.plugins.static_checks import AdmissionFinding

_ROOT = Path(__file__).resolve().parents[3]
POLICY_PATH = _ROOT / "tolerance_policies" / "plugin_oracle_v1.json"

# Deterministic probe displacement (nm); fixed so reports stay
# byte-identical across runs.
_TRANSLATION_DELTA = np.array([0.137, -0.211, 0.061])


def load_policy() -> dict:
    return json.loads(POLICY_PATH.read_text())


def load_entry_point(decl: PluginDoc) -> Callable:
    module_spec, _, attr = decl.entry_point.partition(":")
    try:
        if module_spec.endswith(".py"):
            path = Path(module_spec)
            if not path.is_file():
                raise FileNotFoundError(f"no such file: {path}")
            spec = importlib.util.spec_from_file_location(path.stem, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(module_spec)
        fn = getattr(module, attr)
    except Exception as exc:  # noqa: BLE001 — reported as a finding
        raise PluginAdmissionError(
            f"cannot load entry point {decl.entry_point!r} for plugin "
            f"{decl.name!r}: {type(exc).__name__}: {exc}",
            code="HI-PLG-005") from exc
    if not callable(fn):
        raise PluginAdmissionError(
            f"entry point {decl.entry_point!r} is not callable",
            code="HI-PLG-005")
    return fn


def selection_indices(decl: PluginDoc,
                      system: PhysicalSystemDoc) -> np.ndarray:
    """Row indices into canonical-order positions for the declared
    selection (semantics.md §4: canonical order = sorted particle ids;
    selection order = sorted selection ids, deterministic)."""
    canonical_ids = sorted(p.id for p in system.particles)
    chosen = sorted(decl.selection_atoms) if decl.selection_atoms \
        else canonical_ids
    return np.array([canonical_ids.index(a) for a in chosen], dtype=int)


class _CallableContractError(PluginAdmissionError):
    """Malformed output of the plugin callable (HI-PLG-005)."""

    code = "HI-PLG-005"


def _call(fn: Callable, positions: np.ndarray, box, params, lambdas
          ) -> tuple[float, np.ndarray | None]:
    """Invoke the plugin and force its output into the declared shape of
    the contract. Any malformation is a contract violation (HI-PLG-005),
    not a numeric-behavior failure (HI-PLG-004)."""
    raw = fn(positions, box, params, lambdas)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw), None
    if isinstance(raw, tuple) and len(raw) == 2:
        energy, forces = raw
        if isinstance(energy, (int, float)) and not isinstance(energy, bool):
            energy = float(energy)
        else:
            raise _CallableContractError(
                f"first element of the return pair must be a float, got "
                f"{type(energy).__name__}")
        if forces is None:
            return energy, None
        forces = np.asarray(forces, dtype=np.float64)
        if forces.shape != positions.shape:
            raise _CallableContractError(
                f"forces shape {forces.shape} != positions shape "
                f"{positions.shape}")
        return energy, forces
    raise _CallableContractError(
        f"callable must return float or (float, forces), got "
        f"{type(raw).__name__}")


def call_plugin(fn: Callable, positions: np.ndarray, box, params, lambdas
                ) -> tuple[float, np.ndarray | None]:
    """Public wrapper around the fixed callable contract (used by the
    oracle AND by evaluation): malformed output raises HI-PLG-005."""
    return _call(fn, positions, box, params, lambdas)


def _finding(check: str, ok: bool, *, code: str | None = None,
             message: str = "", metrics: dict | None = None) -> AdmissionFinding:
    return AdmissionFinding(
        stage="oracle", check=check,
        status="pass" if ok else "fail",
        code=None if ok else code, message=message,
        metrics=metrics or {})


def run_oracle_checks(decl: PluginDoc, system: PhysicalSystemDoc,
                      positions: np.ndarray, params: dict[str, float],
                      *, box=None, lambdas=None,
                      ) -> tuple[list[AdmissionFinding], dict]:
    """Run the behavioral oracle. Returns (findings, measured_metrics).

    A load failure or callable-contract violation (HI-PLG-005) becomes a
    FAILING FINDING, not a raised exception: rejection is a report.
    """
    try:
        return _run_oracle_checks(decl, system, positions, params,
                                  box=box, lambdas=lambdas)
    except PluginAdmissionError as exc:
        finding = AdmissionFinding(
            stage="oracle", check="callable_contract", status="fail",
            code=exc.code or "HI-PLG-005", message=str(exc))
        return [finding], {}


def _run_oracle_checks(decl: PluginDoc, system: PhysicalSystemDoc,
                       positions: np.ndarray, params: dict[str, float],
                       *, box, lambdas) -> tuple[list[AdmissionFinding], dict]:
    policy = load_policy()
    fn = load_entry_point(decl)
    idx = selection_indices(decl, system)
    sub = np.asarray(positions, dtype=np.float64)[idx]

    def energy_fn(q: np.ndarray) -> float:
        return _call(fn, q, box, params, lambdas)[0]

    def full_call(q: np.ndarray) -> tuple[float, np.ndarray | None]:
        return _call(fn, q, box, params, lambdas)

    findings: list[AdmissionFinding] = []
    measured: dict = {}

    energy, forces = full_call(sub)

    # determinism: identical inputs -> bitwise identical outputs
    energy2, forces2 = full_call(sub)
    det_ok = (repr(energy) == repr(energy2)
              and ((forces is None) == (forces2 is None))
              and (forces is None
                   or np.array_equal(forces, forces2)))
    findings.append(_finding("determinism", det_ok, code="HI-PLG-004",
                             message="" if det_ok else
                             "identical inputs produced different outputs "
                             "(bitwise comparison of energy and forces)"))

    # finiteness of everything the callable produced
    nonfinite = []
    if not np.isfinite(energy):
        nonfinite.append("energy")
    if forces is not None and not np.all(np.isfinite(forces)):
        nonfinite.append("forces")
    findings.append(_finding("outputs_finite", not nonfinite,
                             code="HI-PLG-004",
                             message="" if not nonfinite else
                             f"non-finite outputs: {nonfinite}"))

    # F = -grad U against five-point central differences
    if decl.provides_forces and forces is not None:
        grad_fd = fd_gradient(sub, energy_fn)
        residual = scaled_residual(forces, -grad_fd)
        measured["max_scaled_force_residual"] = residual
        threshold = policy["threshold"]
        ok = np.isfinite(residual) and residual < threshold
        findings.append(_finding(
            "force_gradient_consistency", ok, code="HI-PLG-004",
            message="" if ok else
            f"declared forces disagree with finite-difference gradient: "
            f"scaled residual {residual:.3e} >= threshold {threshold}",
            metrics={"max_scaled_force_residual": residual,
                     "threshold": threshold}))
    else:
        findings.append(AdmissionFinding(
            stage="oracle", check="force_gradient_consistency",
            status="not_applicable",
            message="plugin does not provide forces; forces would be "
                    "derived numerically at evaluation time"))

    # translation invariance: an energy term must not anchor to absolute
    # lab-frame coordinates
    tol = policy["translation_rel_tol"]
    if box is None:
        shifted = sub + _TRANSLATION_DELTA
        box_arr = None
    else:
        box_arr = np.asarray(box, dtype=np.float64)
        shifted = sub + _TRANSLATION_DELTA * box_arr
    energy_shifted, _ = full_call(shifted)
    rel = abs(energy - energy_shifted) / max(abs(energy), 1.0)
    measured["translation_relative_shift"] = rel
    ok = np.isfinite(rel) and rel <= tol
    findings.append(_finding(
        "translation_invariance", ok, code="HI-PLG-004",
        message="" if ok else
        f"energy changed by relative {rel:.3e} under a rigid translation "
        f"(tolerance {tol}); an energy term must not anchor to absolute "
        "lab-frame coordinates",
        metrics={"translation_relative_shift": rel,
                 "translation_rel_tol": tol}))

    # minimum-image invariance (PBC only): moving one atom by a full box
    # vector must leave the pair energy unchanged
    if box_arr is not None:
        for axis in range(3):
            wrapped = sub.copy()
            wrapped[0, axis] += box_arr[axis]
            energy_wrapped, _ = full_call(wrapped)
            rel_wrap = abs(energy - energy_wrapped) / max(abs(energy), 1.0)
            measured[f"minimum_image_relative_shift_axis{axis}"] = rel_wrap
            if not (np.isfinite(rel_wrap) and rel_wrap <= tol):
                findings.append(_finding(
                    "minimum_image_invariance", False, code="HI-PLG-004",
                    message=f"energy changed by relative {rel_wrap:.3e} "
                            f"when atom 0 moved by one box length along "
                            f"axis {axis}; under PBC a term must be "
                            "minimum-image invariant",
                    metrics={"axis": axis,
                             "minimum_image_relative_shift": rel_wrap,
                             "translation_rel_tol": tol}))
                break
        else:
            findings.append(_finding("minimum_image_invariance", True))

    return findings, measured


# ---------------------------------------------------------------------------
# observable_record (ADR-006 decision 5)

def _scalar_ok(kind: str, v) -> bool:
    if kind == "quantity":
        return isinstance(v, (int, float, np.integer, np.floating)) and \
            not isinstance(v, (bool, np.bool_))
    if kind == "count":
        return isinstance(v, (int, np.integer)) and \
            not isinstance(v, (bool, np.bool_))
    if kind == "flag":
        return isinstance(v, (bool, np.bool_))
    return isinstance(v, str)


def _canon(v):
    """Exact, comparable form of one output value (determinism check)."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v).hex()
    return str(v)


def call_observable(fn: Callable, decl, positions: np.ndarray, box, params,
                    lambdas) -> dict:
    """Invoke an observable_record callable and check the returned record
    against the declared outputs: exact key set, value type per kind,
    None only where nullable. Malformation -> HI-PLG-005."""
    raw = fn(positions, box, params, lambdas)
    if not isinstance(raw, dict):
        raise _CallableContractError(
            f"observable callable must return a dict, got "
            f"{type(raw).__name__}")
    names = [o.name for o in decl.outputs]
    missing = sorted(set(names) - set(raw))
    extra = sorted(set(raw) - set(names))
    if missing or extra:
        raise _CallableContractError(
            f"returned keys differ from declared outputs: missing {missing}, "
            f"undeclared {extra}")
    for o in decl.outputs:
        v = raw[o.name]
        if v is None:
            if not o.nullable:
                raise _CallableContractError(
                    f"output {o.name!r} is None but not declared nullable")
            continue
        if not _scalar_ok(o.kind, v):
            raise _CallableContractError(
                f"output {o.name!r} (kind {o.kind!r}) got "
                f"{type(v).__name__} {v!r}")
    return raw


def run_observable_oracle_checks(decl, system: PhysicalSystemDoc,
                                 positions: np.ndarray,
                                 params: dict[str, float], *, box=None,
                                 lambdas=None,
                                 ) -> tuple[list[AdmissionFinding], dict]:
    """Behavioral oracle for observable_record: callable contract,
    finiteness of quantity fields, bitwise determinism, translation
    invariance per quantity field (v0.1 gate, ADR-006 decision 5).
    Load / factory / contract failures become failing findings."""
    try:
        return _run_observable_oracle_checks(decl, system, positions, params,
                                             box=box, lambdas=lambdas)
    except PluginAdmissionError as exc:
        return [AdmissionFinding(
            stage="oracle", check="callable_contract", status="fail",
            code=exc.code or "HI-PLG-005", message=str(exc))], {}


def _run_observable_oracle_checks(decl, system, positions, params, *, box,
                                  lambdas):
    policy = load_policy()
    factory = load_entry_point(decl)
    try:
        fn = factory(dict(decl.config or {}))
    except Exception as exc:  # noqa: BLE001
        raise _CallableContractError(
            f"factory {decl.entry_point!r} failed: "
            f"{type(exc).__name__}: {exc}") from exc
    if not callable(fn):
        raise _CallableContractError(
            f"factory {decl.entry_point!r} returned a non-callable "
            f"{type(fn).__name__}")
    idx = selection_indices(decl, system)
    sub = np.ascontiguousarray(positions[idx])
    lam = {k: float(v) for k, v in (lambdas or {}).items()
           if k in decl.lambda_namespace}

    def call(q):
        try:
            return call_observable(fn, decl, q.copy(), box, dict(params), lam)
        except PluginAdmissionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _CallableContractError(
                f"callable raised {type(exc).__name__}: {exc}") from exc

    findings: list[AdmissionFinding] = [_finding("callable_contract", True)]
    measured: dict = {}
    quantities = [o.name for o in decl.outputs if o.kind == "quantity"]

    r1 = call(sub)
    nonfinite = sorted(k for k in quantities
                       if r1[k] is not None and not np.isfinite(float(r1[k])))
    findings.append(_finding(
        "finiteness", not nonfinite, code="HI-PLG-004",
        message="" if not nonfinite else
        f"non-finite quantity outputs {nonfinite}"))
    if nonfinite:
        return findings, measured

    r2 = call(sub)
    differ = sorted(o.name for o in decl.outputs
                    if _canon(r1[o.name]) != _canon(r2[o.name]))
    findings.append(_finding(
        "determinism", not differ, code="HI-PLG-004",
        message="" if not differ else
        f"repeated call on identical input changed {differ} (bitwise)"))

    tol = policy["translation_rel_tol"]
    if box is None:
        shifted = sub + _TRANSLATION_DELTA
    else:
        shifted = sub + _TRANSLATION_DELTA * np.asarray(box, dtype=np.float64)
    r3 = call(shifted)
    per_field = {}
    for k in quantities:
        if r1[k] is None or r3[k] is None:
            per_field[k] = None if r1[k] is None and r3[k] is None \
                else float("inf")
            continue
        a, b = float(r1[k]), float(r3[k])
        per_field[k] = abs(a - b) / max(abs(a), 1.0)
    worst = max((v for v in per_field.values() if v is not None),
                default=0.0)
    bad = sorted(k for k, v in per_field.items()
                 if v is not None and not (np.isfinite(v) and v <= tol))
    measured["translation_relative_shift"] = worst
    measured["translation_relative_shift_per_field"] = per_field
    findings.append(_finding(
        "translation_invariance", not bad, code="HI-PLG-004",
        message="" if not bad else
        f"quantity outputs {bad} changed by more than relative {tol} under "
        "a rigid translation",
        metrics={"translation_relative_shift": worst,
                 "translation_rel_tol": tol}))
    return findings, measured
