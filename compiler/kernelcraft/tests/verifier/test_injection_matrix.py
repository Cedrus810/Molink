"""批次 2 验收:缺陷注入基线全数落网 + D-7 覆盖闭环(03 批次 2;04 §3)。

每条注入:期望码必须出现在诊断中(主诉规则号正确),诊断 ref 含规则号。
R-01…R-09 每条至少被一个注入命中(D-7:没有负向测试的规则视为未实现)。
"""
import pytest

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.analysis.verifier import rules
from defect_injection import INJECTIONS
from test_rules_positive import SPECS


@pytest.mark.parametrize(
    "iid,base,expected,fn",
    [pytest.param(iid, base, expected, fn, id=iid)
     for iid, base, expected, fn in INJECTIONS],
)
def test_injection_caught(iid, base, expected, fn):
    ir = fn(build_step_ir(SPECS[base]))
    diags = rules.verify(ir)
    codes = {x.code for x in diags}
    for e in expected:
        assert e in codes, (
            f"{iid}: 缺 {e};实际 {sorted(codes)}\n"
            + "\n".join(x.to_dict().__repr__() for x in diags))
    refs = {x.ref for x in diags if x.code in expected}
    assert refs, f"{iid}: 期望码的诊断缺 ref 规则号"


def test_d7_coverage_loop():
    """D-7 闭环:KC-E001…E009 每条规则至少被一个注入命中。"""
    covered = set()
    for _iid, _base, expected, _fn in INJECTIONS:
        for e in expected:
            covered.add(int(e.split("KC-E")[1]))
    assert covered == set(range(1, 10)), (
        f"未覆盖的规则:{sorted(set(range(1, 10)) - covered)}")


def test_nt02_is_primary_e006_not_e001():
    """判别:NT-02(陈旧力)读的 positions@t 属携带输入,R-01 不得误报主诉;
    主诉必须是 R-06。"""
    from defect_injection import INJECTIONS
    fn = dict((iid, f) for iid, _b, _e, f in INJECTIONS)["NT-02"]
    ir = fn(build_step_ir(SPECS["c0"]))
    diags = rules.verify(ir)
    assert {x.code for x in diags} == {"KC-E006"}  # 干净的单码落网
    assert all(x.ref == "R-06" for x in diags)
