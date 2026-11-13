"""golden 字节比对(03 批次 1 验收:同输入字节级同输出,D-6/I5)。

不一致 = 设计或实现变了:先人工 review diff,确认后运行
tests/ir/regen_golden.py 重生成;不允许静默重生成。
"""
from pathlib import Path

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.frontends import step_spec
from kernelcraft.tools.dump import dot, json_ir

import pytest

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
EXAMPLES = HERE.parent.parent / "examples" / "step_specs"

CASES = ["c0", "c1"]


def _built(name):
    spec, diags = step_spec.load_spec_file(EXAMPLES / f"{name}.json",
                                           check_files=False)
    assert diags == [], [x.to_dict() for x in diags]
    return build_step_ir(spec)


@pytest.mark.parametrize("name", CASES)
def test_golden_ir_json(name):
    expected = (GOLDEN / f"{name}.ir.json").read_text(encoding="utf-8")
    actual = json_ir.dump_json(_built(name))
    assert actual == expected, (
        f"{name}.ir.json 与 golden 不一致;先人工 review diff,确认后运行 "
        "tests/ir/regen_golden.py 重生成")


@pytest.mark.parametrize("name", CASES)
def test_golden_ir_dot(name):
    expected = (GOLDEN / f"{name}.ir.dot").read_text(encoding="utf-8")
    actual = dot.dump_dot(_built(name))
    assert actual == expected, (
        f"{name}.ir.dot 与 golden 不一致;先人工 review diff,确认后运行 "
        "tests/ir/regen_golden.py 重生成")


def test_double_run_byte_identical():
    """同环境同输入重跑,计划层工件逐字节相等(D-6)。"""
    for name in CASES:
        assert json_ir.dump_json(_built(name)) == json_ir.dump_json(_built(name))
        assert dot.dump_dot(_built(name)) == dot.dump_dot(_built(name))
