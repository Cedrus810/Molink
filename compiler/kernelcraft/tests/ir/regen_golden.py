"""重生成 golden(设计变更后手动运行;先人工 review diff 再提交):

    PYTHONPATH=compiler python tests/ir/regen_golden.py

golden = 示例 spec 的计划层工件(IR JSON + DOT),字节级基线(D-6/I5)。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # compiler/

from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.frontends import step_spec  # noqa: E402
from kernelcraft.tools.dump import dot, json_ir  # noqa: E402

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
EXAMPLES = HERE.parent.parent / "examples" / "step_specs"

GOLDEN.mkdir(exist_ok=True)
for name in ("c0", "c1"):
    spec, diags = step_spec.load_spec_file(EXAMPLES / f"{name}.json",
                                           check_files=False)
    assert not diags, [x.to_dict() for x in diags]
    ir = build_step_ir(spec)
    (GOLDEN / f"{name}.ir.json").write_text(json_ir.dump_json(ir), encoding="utf-8")
    (GOLDEN / f"{name}.ir.dot").write_text(dot.dump_dot(ir), encoding="utf-8")
    print(f"regenerated golden/{name}.ir.json / golden/{name}.ir.dot")
