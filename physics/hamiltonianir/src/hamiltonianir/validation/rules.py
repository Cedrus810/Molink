"""M0 validation rules (#008).

Structural rules re-derive facts from the PhysicalSystem itself (never
trust that the caller went through the doc pipeline). Physical rules need
a bound interpreter and compare against finite differences / invariances.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.derivatives import fd_gradient, fd_scalar, scaled_residual
from hamiltonianir.errors import HIRError
from hamiltonianir.operators import get_operator
from hamiltonianir.validation.base import CheckContext, CheckOutcome, ValidationRule

_ROOT = Path(__file__).resolve().parents[3]
POLICY_PATH = _ROOT / "tolerance_policies" / "force_fd_v1.json"


def _policy() -> dict:
    return json.loads(POLICY_PATH.read_text())


def _failing(residuals: dict[str, float], threshold: float) -> dict:
    """Residuals that fail the policy. A non-finite residual (NaN/Inf)
    always fails: `nan >= threshold` is False, so a plain comparison
    would silently pass it."""
    return {name: value for name, value in residuals.items()
            if not np.isfinite(value) or value >= threshold}


def _nonfinite_observables(rep) -> list[str]:
    """Names of non-finite observables in an EnergyReport-like result."""
    bad = []
    if not np.isfinite(rep.total_energy):
        bad.append("total_energy")
    if not np.all(np.isfinite(rep.forces)):
        bad.append("forces")
    for t in rep.terms:
        if not np.isfinite(t.energy):
            bad.append(f"{t.name}.energy")
        if not np.all(np.isfinite(t.forces)):
            bad.append(f"{t.name}.forces")
        dudl = getattr(t, "dudlambda", None)
        if dudl is not None and not np.isfinite(dudl):
            bad.append(f"{t.name}.dudlambda")
    return bad


class UnitsConsistencyRule(ValidationRule):
    """Re-bind every term against its operator contract; dimensional or
    arity problems localize to the offending term."""
    id = "units_consistency"

    def check(self, ctx: CheckContext) -> CheckOutcome:
        errors: dict[str, dict] = {}
        for term in ctx.system.terms:
            try:
                get_operator(term.operator).bind_term(term, ctx.system)
            except HIRError as exc:
                errors[term.name] = {"code": exc.code, "message": str(exc)}
        if errors:
            return CheckOutcome(
                rule=self.id, applicable=True, status="fail",
                metrics={"failing_terms": sorted(errors), "errors": errors},
                message="one or more terms fail their operator contract")
        return CheckOutcome(rule=self.id, applicable=True, status="pass",
                            metrics={"checked_terms":
                                     len(ctx.system.terms)})


class ParameterRefsResolvedRule(ValidationRule):
    """Every referenced parameter name resolves within the system (structural
    belt-and-suspenders; the doc layer enforces this at load time)."""
    id = "parameter_refs_resolved"

    def check(self, ctx: CheckContext) -> CheckOutcome:
        known = set(ctx.system.parameters)
        dangling: dict[str, list] = {}
        for term in ctx.system.terms:
            refs = list(term.parameter_refs or [])
            if term.lambda_scaling is not None:
                ls = term.lambda_scaling
                refs += list(ls.endpoints_a) + list(ls.endpoints_b)
            missing = sorted(set(refs) - known)
            if missing:
                dangling[term.name] = missing
        if dangling:
            return CheckOutcome(
                rule=self.id, applicable=True, status="fail",
                metrics={"dangling": dangling},
                message="unresolved parameter references")
        return CheckOutcome(rule=self.id, applicable=True, status="pass",
                            metrics={"checked_terms": len(ctx.system.terms)})


class ForceGradientConsistencyRule(ValidationRule):
    """F = -grad_q U per term and for the total, central differences,
    threshold from tolerance_policies/force_fd_v1.json."""
    id = "force_gradient_consistency"
    needs_interpreter = True

    def check(self, ctx: CheckContext) -> CheckOutcome:
        policy = _policy()
        itp = ctx.interpreter
        assert itp is not None
        rep = itp.evaluate(ctx.positions, ctx.lambdas)

        def energy_of(term_name: str | None):
            def f(pos: np.ndarray) -> float:
                r = itp.evaluate(pos, ctx.lambdas)
                return r.total_energy if term_name is None \
                    else r.term(term_name).energy
            return f

        nonfinite = _nonfinite_observables(rep)
        residuals: dict[str, float] = {}
        for t in rep.terms:
            grad = fd_gradient(ctx.positions, energy_of(t.name))
            residuals[t.name] = scaled_residual(-t.forces, grad)
        grad = fd_gradient(ctx.positions, energy_of(None))
        residuals["__total__"] = scaled_residual(-rep.forces, grad)

        failing = _failing(residuals, policy["threshold"])
        status = "fail" if failing or nonfinite else "pass"
        message = ""
        if nonfinite:
            message = "non-finite backend observables"
        elif failing:
            message = "F = -grad U violated"
        return CheckOutcome(
            rule=self.id, applicable=True, status=status,
            metrics={"residuals": residuals,
                     "failing": failing,
                     "nonfinite_observables": nonfinite,
                     "threshold": policy["threshold"]},
            tolerance_policy_id=policy["policy_id"],
            message=message)


class LambdaGradientConsistencyRule(ValidationRule):
    """dU/dlambda (analytic, linear endpoints) vs finite difference in
    lambda, for every lambda-scaled term with a provided value."""
    id = "lambda_gradient_consistency"
    needs_interpreter = True

    def applicable(self, ctx: CheckContext) -> bool:
        return any(t.lambda_scaling is not None for t in ctx.system.terms)

    def inapplicable_reason(self, ctx: CheckContext) -> str:
        return "system declares no lambda-scaled terms"

    def check(self, ctx: CheckContext) -> CheckOutcome:
        policy = _policy()
        itp = ctx.interpreter
        assert itp is not None
        residuals: dict[str, float] = {}
        missing: list[str] = []
        nonfinite: list[str] = []
        for term in ctx.system.terms:
            if term.lambda_scaling is None:
                continue
            name = term.lambda_scaling.lambda_name
            if name not in ctx.lambdas:
                missing.append(term.name)
                continue
            lam = ctx.lambdas[name]
            rep = itp.evaluate(ctx.positions, ctx.lambdas)
            nonfinite += [f"{term.name}:{o}"
                          for o in _nonfinite_observables(rep)]
            analytic = rep.term(term.name).dudlambda
            # bounded stencil: lambda outside [lower, upper] is not a
            # legal model state (HI-SEM-003), so endpoints use one-sided
            # differences instead of sampling across the boundary
            lp = ctx.system.lambda_parameters[name]
            fd = fd_scalar(
                lam, lambda l: itp.evaluate(ctx.positions, {**ctx.lambdas,
                                                            name: l})
                .term(term.name).energy, lower=lp.lower, upper=lp.upper)
            residuals[term.name] = abs(analytic - fd) / max(abs(fd), 1.0)
        threshold = policy["lambda_threshold"]
        failing = _failing(residuals, threshold)
        if missing:
            return CheckOutcome(
                rule=self.id, applicable=True, status="fail",
                metrics={"residuals": residuals,
                         "missing_lambda_value": sorted(missing)},
                tolerance_policy_id=policy["policy_id"],
                message="lambda term evaluated without a lambda value")
        nonfinite = sorted(set(nonfinite))
        status = "fail" if failing or nonfinite else "pass"
        message = ""
        if nonfinite:
            message = "non-finite backend observables"
        elif failing:
            message = "dU/dlambda mismatch"
        return CheckOutcome(
            rule=self.id, applicable=True, status=status,
            metrics={"residuals": residuals,
                     "failing": failing,
                     "nonfinite_observables": nonfinite,
                     "threshold": threshold},
            tolerance_policy_id=policy["policy_id"],
            message=message)


class TranslationInvarianceRule(ValidationRule):
    """No external fields in M0 -> energy and forces are translation
    invariant (holds under min-image PBC too: only differences enter)."""
    id = "translation_invariance"
    needs_interpreter = True

    def check(self, ctx: CheckContext) -> CheckOutcome:
        itp = ctx.interpreter
        assert itp is not None
        shift = np.array([0.37, -0.21, 0.13])
        r1 = itp.evaluate(ctx.positions, ctx.lambdas)
        r2 = itp.evaluate(ctx.positions + shift, ctx.lambdas)
        energy_rel = abs(r2.total_energy - r1.total_energy) / \
            max(abs(r1.total_energy), 1e-12)
        force_rel = float(np.max(np.abs(r2.forces - r1.forces))) / \
            max(float(np.max(np.abs(r1.forces))), 1.0)
        ok = energy_rel < 1e-10 and force_rel < 1e-8
        return CheckOutcome(
            rule=self.id, applicable=True,
            status="pass" if ok else "fail",
            metrics={"energy_rel_diff": energy_rel,
                     "force_rel_diff": force_rel,
                     "thresholds": {"energy": 1e-10, "force": 1e-8}})


M0_RULES = (
    UnitsConsistencyRule(),
    ParameterRefsResolvedRule(),
    ForceGradientConsistencyRule(),
    LambdaGradientConsistencyRule(),
    TranslationInvarianceRule(),
)
