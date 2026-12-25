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


# ---------------------------------------------------------------------------
# force_provider (ADR-008, 2026-12-07)

FORCE_GPU_POLICY_PATH = _ROOT / "tolerance_policies" / \
    "force_provider_gpu_v4.json"  # v1, v2 superseded 2026-12-07 (ADR-008); v3 -> v4 2026-12-16 (offset-free energy checks)


def force_policy(decl) -> dict:
    """double -> plugin_oracle_v1 (unchanged, ADR-004); mixed/single ->
    force_provider_gpu_v4 (thresholds from measurement, ADR-008 §4; v1-v3 superseded; v4 = v3 + offset-free
    energy checks, 2026-12-16)."""
    if decl.precision == "double":
        return load_policy()
    return json.loads(FORCE_GPU_POLICY_PATH.read_text())


def _force_call(fn: Callable, positions: np.ndarray, box, n: int
                ) -> tuple[float, np.ndarray]:
    try:
        out = fn(positions, box)
    except Exception as exc:  # noqa: BLE001 - a crash is a contract failure
        raise PluginAdmissionError(
            f"force_provider evaluator raised {exc!r}",
            code="HI-PLG-005") from exc
    if not (isinstance(out, tuple) and len(out) == 2):
        raise PluginAdmissionError(
            "force_provider evaluator must return (energy, forces)",
            code="HI-PLG-005")
    e, f = out
    try:
        e = float(e)
        f = np.asarray(f, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PluginAdmissionError(
            f"force_provider evaluator returned non-numeric output: {exc}",
            code="HI-PLG-005") from exc
    if f.shape != (n, 3):
        raise PluginAdmissionError(
            f"force_provider forces shape {f.shape} != ({n}, 3)",
            code="HI-PLG-005")
    return e, f


def fd_atoms(n: int, k: int | None) -> np.ndarray:
    """Atoms whose coordinates the FD check perturbs: all (k None) or k
    evenly spaced indices (deterministic, reports stay reproducible)."""
    if k is None or k >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, k).round().astype(int))


def _fd_subset(q: np.ndarray, energy_fn, atoms: np.ndarray, h: float
               ) -> np.ndarray:
    """Five-point central differences with a fixed step h (nm) on the
    coordinates of `atoms` only; returns (len(atoms), 3)."""
    grad = np.zeros((len(atoms), 3))
    for r, i in enumerate(atoms):
        for k in range(3):
            vals = []
            for d in (h, 2 * h, -h, -2 * h):
                p = q.copy()
                p[i, k] += d
                vals.append(energy_fn(p))
            f1, f2, f_1, f_2 = vals
            grad[r, k] = (-f2 + 8.0 * f1 - 8.0 * f_1 + f_2) / (12.0 * h)
    return grad


def _check(check: str, value: float, limit, code: str, what: str,
           metrics: dict) -> AdmissionFinding:
    if limit is None:  # a policy without a calibrated limit never passes
        return _finding(check, False, code="HI-PLG-004",
                        message=f"{what}: tolerance policy has no "
                                "calibrated limit for this check",
                        metrics=metrics)
    ok = bool(np.isfinite(value) and value <= limit)
    return _finding(check, ok, code=code,
                    message="" if ok else
                    f"{what} {value:.3e} > limit {limit}", metrics=metrics)


def run_force_oracle_checks(decl, system: PhysicalSystemDoc,
                            positions: np.ndarray, *, box=None,
                            ) -> tuple[list[AdmissionFinding], dict]:
    """Behavioral oracle of a ForceProviderDoc. Returns (findings,
    measured). Load / call contract failures become failing findings
    (HI-PLG-005), as for energy terms."""
    try:
        return _run_force_oracle_checks(decl, system, positions, box=box)
    except PluginAdmissionError as exc:
        return [AdmissionFinding(
            stage="oracle", check="callable_contract", status="fail",
            code=exc.code or "HI-PLG-005", message=str(exc))], {}


def _run_force_oracle_checks(decl, system, positions, *, box):
    policy = force_policy(decl)
    factory = load_entry_point(decl)
    try:
        fn = factory(decl.config)
    except Exception as exc:  # noqa: BLE001
        raise PluginAdmissionError(
            f"force_provider factory {decl.entry_point!r} failed: {exc!r}",
            code="HI-PLG-005") from exc
    if not callable(fn):
        raise PluginAdmissionError(
            f"force_provider factory {decl.entry_point!r} did not return a "
            "callable", code="HI-PLG-005")
    q = np.asarray(positions, dtype=np.float64)
    n = q.shape[0]
    box_arr = None if box is None else np.asarray(box, dtype=np.float64)
    if decl.periodic and box_arr is None:
        raise PluginAdmissionError(
            "periodic force_provider needs the box (3, 3) nm",
            code="HI-PLG-005")

    def call(p):
        return _force_call(fn, p, box_arr, n)

    findings: list[AdmissionFinding] = []
    measured: dict = {"policy_id": policy["policy_id"]}
    energy, forces = call(q)
    fmax = float(np.max(np.abs(forces))) if forces.size else 0.0
    measured["energy"] = energy
    measured["max_abs_force"] = fmax

    # determinism: bitwise (double) or bounded by measured run-to-run noise
    reps = [call(q) for _ in range(int(policy.get("determinism_repeats", 1)))]
    de = max(abs(e - energy) for e, _ in reps)
    df = max(float(np.max(np.abs(f - forces))) for _, f in reps)
    measured["determinism_energy_rel"] = de / max(abs(energy), 1.0)
    measured["determinism_force_scaled"] = df / max(fmax, 1.0)
    if policy.get("determinism") == "bitwise":
        ok = all(repr(e) == repr(energy) and np.array_equal(f, forces)
                 for e, f in reps)
        findings.append(_finding(
            "determinism", ok, code="HI-PLG-004",
            message="" if ok else "identical inputs produced different "
            "outputs (bitwise comparison of energy and forces)"))
    else:
        findings.append(_check(
            "determinism_energy", measured["determinism_energy_rel"],
            policy.get("determinism_energy_rel"), "HI-PLG-004",
            "repeat-evaluation energy spread (relative)", {}))
        findings.append(_check(
            "determinism_forces", measured["determinism_force_scaled"],
            policy.get("determinism_force_scaled"), "HI-PLG-004",
            "repeat-evaluation force spread (scaled)", {}))

    nonfinite = [k for k, v in (("energy", np.isfinite(energy)),
                                ("forces", np.all(np.isfinite(forces))))
                 if not v]
    findings.append(_finding("outputs_finite", not nonfinite,
                             code="HI-PLG-004",
                             message="" if not nonfinite else
                             f"non-finite outputs: {nonfinite}"))

    # 2026-12-16 (v4): the same energy checks without the |E| normalisation. A force-equivalent
    # shift 1.5*|dE| / (h * max(max|F|, 1)) against the calibrated FD threshold: independent of a
    # constant energy offset (a huge absolute energy no longer hides an energy error).
    ofe_pending = bool(policy.get("offset_free_energy")) and policy.get("fd_step_nm") is not None
    if ofe_pending:
        measured["offset_free_energy_scale"] = float(policy["fd_step_nm"]) * max(fmax, 1.0) / 1.5
        if policy.get("determinism") != "bitwise":
            v = de / measured["offset_free_energy_scale"]
            measured["determinism_energy_offset_free"] = v
            findings.append(_check(
                "determinism_energy_offset_free", v, policy.get("threshold"), "HI-PLG-004",
                "repeat-evaluation energy spread (force-equivalent, offset-free)", {}))

    # F = -grad U against five-point central differences
    def energy_fn(p):
        return call(p)[0]
    if policy.get("fd_step_nm") is None:  # plugin_oracle_v1 step rule
        atoms = np.arange(n)
        grad = fd_gradient(q, energy_fn)
    else:
        atoms = fd_atoms(n, policy.get("fd_atoms"))
        grad = _fd_subset(q, energy_fn, atoms, float(policy["fd_step_nm"]))
    residual = scaled_residual(forces[atoms], -grad)
    measured["max_scaled_force_residual"] = residual
    measured["fd_atoms"] = int(len(atoms))
    findings.append(_check(
        "force_gradient_consistency", residual, policy.get("threshold"),
        "HI-PLG-004", "forces vs finite-difference gradient: scaled residual",
        {"max_scaled_force_residual": residual}))

    # translation invariance; minimum image (periodic)
    tol = policy.get("translation_rel_tol")
    shift = _TRANSLATION_DELTA if box_arr is None \
        else _TRANSLATION_DELTA @ box_arr
    e_shift = call(q + shift)[0]
    rel = abs(energy - e_shift) / max(abs(energy), 1.0)
    if ofe_pending:
        v = abs(energy - e_shift) / measured["offset_free_energy_scale"]
        measured["translation_offset_free"] = v
        findings.append(_check(
            "translation_invariance_offset_free", v, policy.get("threshold"), "HI-PLG-004",
            "energy change under a rigid translation (force-equivalent, offset-free)", {}))
    measured["translation_relative_shift"] = rel
    findings.append(_check(
        "translation_invariance", rel, tol, "HI-PLG-004",
        "energy change under a rigid translation (relative)",
        {"translation_relative_shift": rel}))
    if box_arr is not None:
        worst, worst_abs = 0.0, 0.0
        for axis in range(3):
            p = q.copy()
            p[0] += box_arr[axis]
            d_abs = abs(energy - call(p)[0])
            worst = max(worst, d_abs / max(abs(energy), 1.0))
            worst_abs = max(worst_abs, d_abs)
        if ofe_pending:
            v = worst_abs / measured["offset_free_energy_scale"]
            measured["minimum_image_offset_free"] = v
            findings.append(_check(
                "minimum_image_invariance_offset_free", v, policy.get("threshold"), "HI-PLG-004",
                "energy change when atom 0 moves by one box vector (force-equivalent, offset-free)", {}))
        measured["minimum_image_relative_shift"] = worst
        findings.append(_check(
            "minimum_image_invariance", worst, tol, "HI-PLG-004",
            "energy change when atom 0 moves by one box vector (relative)",
            {"minimum_image_relative_shift": worst}))
    if callable(getattr(fn, "quantities", None)):
        _quantity_checks(fn, q, box_arr, n, policy, findings, measured)
    return findings, measured


def _quantity_checks(fn, q, box, n, policy, findings, measured) -> None:
    """Extra outputs of a force_provider (MOLINK ABI v1, 2026-12-22). `fn.quantities()` returns, for the last evaluation,
    {"virial": (3, 3) dE/dh or None, "atom_energies": (N,) or None}; h = box vectors as rows, fixed fractional coordinates,
    kJ/mol/nm. `fn.diagonal_box_only` (optional): the evaluator can only change the box lengths. No new constants: the limits are the policy's calibrated FD threshold and relative energy tolerance.

    atom_energies: they sum to the energy.
    virial: against five-point central differences of the energy in the six box components OpenMM lets one change
    (reduced form: a along x, b in the xy plane); the other three follow from rotation invariance, i.e. h^T dE/dh symmetric."""
    energy = _force_call(fn, q, box, n)[0]
    out = fn.quantities()
    ae, v = out.get("atom_energies"), out.get("virial")
    if ae is not None:
        ae = np.asarray(ae, dtype=np.float64)
        rel = abs(float(np.sum(ae)) - energy) / max(abs(energy), 1.0) if ae.shape == (n,) else float("inf")
        measured["atom_energies_sum_relative"] = rel
        findings.append(_check(
            "atom_energies_sum", rel, policy.get("translation_rel_tol"), "HI-PLG-004",
            f"sum of the per-atom energies (shape {ae.shape}) vs the energy (relative)", {}))
    if v is None:
        return
    if box is None:
        findings.append(_finding("virial_gradient_consistency", False, code="HI-PLG-004",
                                 message="virial reported for a non-periodic system"))
        return
    v = np.asarray(v, dtype=np.float64).reshape(3, 3)
    frac = q @ np.linalg.inv(box)
    h = float(policy.get("fd_step_nm") or 1e-4)
    lower = [(a, b) for a in range(3) for b in range(a + 1)
             if a == b or not getattr(fn, "diagonal_box_only", False)]
    measured["virial_components_checked"] = len(lower)
    fd = np.zeros((3, 3))
    for a, b in lower:
        vals = []
        for d in (h, 2 * h, -h, -2 * h):
            bx = box.copy()
            bx[a, b] += d
            vals.append(_force_call(fn, frac @ bx, bx, n)[0])
        f1, f2, f_1, f_2 = vals
        fd[a, b] = (-f2 + 8.0 * f1 - 8.0 * f_1 + f_2) / (12.0 * h)
    scale = max(float(np.max(np.abs(v))), 1.0)
    residual = max(abs(v[a, b] - fd[a, b]) for a, b in lower) / scale
    hv = box.T @ v
    asym = float(np.max(np.abs(hv - hv.T))) / max(float(np.max(np.abs(hv))), 1.0)
    measured["virial"] = v.tolist()
    measured["virial_max_scaled_residual"] = residual
    measured["virial_asymmetry"] = asym
    findings.append(_check(
        "virial_gradient_consistency", residual, policy.get("threshold"), "HI-PLG-004",
        "virial vs finite-difference dE/dh: scaled residual", {"virial_max_scaled_residual": residual}))
    findings.append(_check(
        "virial_symmetry", asym, policy.get("threshold"), "HI-PLG-004",
        "antisymmetric part of h^T dE/dh (scaled)", {"virial_asymmetry": asym}))
