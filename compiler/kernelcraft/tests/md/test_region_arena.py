"""力区域中间缓冲 arena(P2.2,2026-12-16;用户对 P2.1–P2.5 说"开干")。

判据:打包后的计划与不打包的计划算同一组 kernel,发射序相同,只有 scratch 的地址变了;能量相对 1e-12、
力 ≤ 1e-10·max(max|F|, 1)(同 test_cv_bias)。另查 arena 字节数不大于原来逐个 cudaMalloc 的占用(每块按 256 字节对齐)、复核能抓到人为造的重叠。
"""
import copy

import numpy as np
import pytest

from kernelcraft.runtime import force_region

from test_cv_group import _close, _mixed_ops, _refs, _spec, _table_coeffs  # noqa: F401
from test_cv_group import lib  # noqa: F401


@pytest.mark.parametrize("cse", [False, True])
def test_arena_matches_separate_slots(lib, cse):  # noqa: F811
    spec, x = _spec(_mixed_ops())
    refs = _refs(x)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    c = {"T2": _table_coeffs(spec["operators"][-1])}
    r0 = force_region.export(copy.deepcopy(spec), refs=refs, cse=cse)
    r1 = force_region.export(copy.deepcopy(spec), refs=refs, cse=cse, memory="arena")
    m = r1["explain"]["memory"]
    assert m["arena_bytes"] <= m["before_alloc_bytes"] and m["scratch_slots"] > 0
    if not cse:  # 不分组时各 cv_bias 有自己的 scratch,区间互不相交:arena 应小于原来的字节数总和
        assert m["arena_bytes"] < m["before_bytes"]
    assert [d["op_name"] for d in r1["launches"]] == [d["op_name"] for d in r0["launches"]]
    f0, e0 = force_region.run(lib, r0, x, box, tables=c)
    f1, e1 = force_region.run(lib, r1, x, box, tables=c)
    _close(f1, e1, f0, e0)


def test_verify_catches_overlap():
    spec, x = _spec(_mixed_ops())
    r0 = force_region.export(copy.deepcopy(spec), refs=_refs(x))
    r1, _rep = force_region.pack_scratch_arena(r0)
    assert force_region.verify_scratch_arena(r1, r0) == []
    # 人为让能量分量块(整段存活)与另一个 scratch 槽同址
    iv = force_region._scratch_intervals(r0)
    whole = [s for s, v in iv.items() if v[0] == -1]
    other = [s for s in iv if s not in whole]
    assert whole and other
    r1["slots"][other[0]]["offset"] = r1["slots"][whole[0]]["offset"]
    assert force_region.verify_scratch_arena(r1, r0)


def test_module_plan_text_roundtrip(tmp_path):
    spec, x = _spec(_mixed_ops())
    r1 = force_region.export(copy.deepcopy(spec), refs=_refs(x), cse=True, memory="arena")
    p = tmp_path / "plan.txt"
    force_region.write_module_plan(r1, p)
    txt = p.read_text().splitlines()
    assert txt[0] == "KCREGION 1" and any(line.startswith("view ") for line in txt)
