"""构建入口:spec(dict)→ StepIR(dict)(批次 0–2)。

pass 序(06 §2):elaborate → contract_check → epoch_ssa → effect_alias →
dag → liveness → verifier(R-01…R-09)。

防线(双层):非法 spec 在前端已拒,这里再跑一次 P0+P1,发现任何诊断即
ValueError——绝不静默构造;Verifier 拒绝(诊断非空)同样 raise——
spec 构建的合法计划必须零诊断,非空即内部 bug。
"""
from __future__ import annotations

from ..api import schema_check
from ..frontends import validate as _fe_validate
from . import dag, effect_alias, elaborate, epoch_ssa, liveness
from ..ir.step_ir import add_pass
from .verifier import rules as _rules


def build_step_ir(spec):
    diags = list(schema_check.check(spec)) + list(
        _fe_validate.validate_spec(spec, check_files=False))
    if diags:
        detail = ";".join(f"{x.code} {x.pointer}" for x in diags)
        raise ValueError(f"spec 未通过前端校验,拒绝构建 IR:{detail}")
    ir = elaborate.elaborate(spec)
    elaborate.contract_check(ir, spec)
    epoch_ssa.run(ir)
    effect_alias.run(ir)
    dag.run(ir)
    liveness.run(ir)
    vdiags = _rules.verify(ir)
    ir["diagnostics"] = sorted(vdiags)
    add_pass(ir, "verifier")
    if vdiags:
        detail = ";".join(f"{x.code}[{x.ref}] {x.pointer}" for x in vdiags)
        raise ValueError(f"Verifier 拒绝计划:{detail}")
    return ir
