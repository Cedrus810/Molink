"""Rule runner: structural rules first; physical rules only if the system
binds. A system that fails binding reports physical rules as
not_applicable with the binding error — never silently skipped."""

from __future__ import annotations

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.errors import HIRError
from hamiltonianir.validation.base import CheckContext, CheckOutcome
from hamiltonianir.validation.rules import M0_RULES

_RULES = {rule.id: rule for rule in M0_RULES}


def list_rule_ids() -> list[str]:
    return sorted(_RULES)


def run_checks(system, positions, lambdas: dict[str, float] | None = None,
               rule_ids: list[str] | None = None,
               interpreter=None) -> list[CheckOutcome]:
    """`interpreter` lets callers substitute a wrapped backend (defect
    injection); left None, the plain NumPy reference interpreter is built."""
    ctx = CheckContext(system=system, positions=positions,
                       lambdas=dict(lambdas) if lambdas else {})
    selected = [_RULES[r] for r in (rule_ids or list(_RULES))]

    outcomes: list[CheckOutcome] = []
    bind_error: HIRError | None = None
    for rule in selected:
        if rule.needs_interpreter:
            continue
        if not rule.applicable(ctx):
            outcomes.append(CheckOutcome(
                rule=rule.id, applicable=False, status="not_applicable",
                message=rule.inapplicable_reason(ctx)))
        else:
            outcomes.append(rule.check(ctx))

    physical = [r for r in selected if r.needs_interpreter]
    if physical:
        if any(o.status == "fail" for o in outcomes):
            reason = "structural rules failed; physical rules not run"
            for rule in physical:
                if not rule.applicable(ctx):
                    outcomes.append(CheckOutcome(
                        rule=rule.id, applicable=False,
                        status="not_applicable",
                        message=rule.inapplicable_reason(ctx)))
                else:
                    outcomes.append(CheckOutcome(
                        rule=rule.id, applicable=True,
                        status="not_applicable", message=reason))
        else:
            try:
                bound = (interpreter if interpreter is not None
                         else NumPyReferenceInterpreter(system))
                ctx = CheckContext(
                    system=system, positions=positions,
                    lambdas=dict(lambdas) if lambdas else {},
                    interpreter=bound)
            except HIRError as exc:
                bind_error = exc
            for rule in physical:
                if not rule.applicable(ctx):
                    outcomes.append(CheckOutcome(
                        rule=rule.id, applicable=False,
                        status="not_applicable",
                        message=rule.inapplicable_reason(ctx)))
                elif bind_error is not None:
                    outcomes.append(CheckOutcome(
                        rule=rule.id, applicable=True,
                        status="not_applicable",
                        message=f"system failed to bind: {bind_error.code}"))
                else:
                    outcomes.append(rule.check(ctx))
    return outcomes
