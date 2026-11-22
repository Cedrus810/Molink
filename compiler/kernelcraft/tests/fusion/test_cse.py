"""共享项识别与报告(M-D 第二段 D3,docs/PLAN_2026-11-22_MD2_FOUNDATION.md):计数与手算一致;
没有重复时报告标记为无重复、力区域计划不带 cse 键;登记算子的自定义 terms 参与计数。无 GPU。"""
import copy

import numpy as np

from kernelcraft.analysis import cse
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.api import operators_registry as reg
from kernelcraft.runtime import force_region
from kernelcraft.verification import systems


def _dist(name, i, j):
    return {"name": name, "type": "cv_distance_bias", "kind": "force_provider",
            "params": {"i": i, "j": j, "k": 5.0, "d0": 0.8},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _contact(name, a, b, r0=0.5):
    return {"name": name, "type": "cv_contact_bias", "kind": "force_provider",
            "params": {"group_a": {"indices": a}, "group_b": {"indices": b}, "r0": r0, "p": 6, "k": 1.0, "c0": 1.0},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _spec(extra):
    spec, *_ = systems.cv_md_system(0, 0)
    ops = [o for o in spec["operators"] if o["type"] != "rmsd_observer"] + extra
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec


def _report(spec):
    return cse.report(build_step_ir(copy.deepcopy(spec)), spec["system"]["pbc"])


def test_hand_counts():
    # distance:(0,5)、(5,0)(同一对反序)、(1,2);contact c1 = {0,1}×{2,3},c2 = {1,0}×{3,9}(同 r0、p)
    # pair 请求 3 + 4 + 4 = 11;唯一 {05,12,02,03,13,19,09} = 7((1,2) 被 distance 与 c1 共用)
    # pair_switch 请求 8;唯一 6((0,3)、(1,3) 两个 contact 共用);point 请求 6,唯一 {0,5,1,2} = 4
    r = _report(_spec([_dist("d1", 0, 5), _dist("d2", 5, 0), _dist("d3", 1, 2),
                       _contact("c1", [0, 1], [2, 3]), _contact("c2", [1, 0], [3, 9])]))
    assert r["kinds"]["pair"] == {"requested": 11, "unique": 7}
    assert r["kinds"]["pair_switch"] == {"requested": 8, "unique": 6}
    assert r["kinds"]["point"] == {"requested": 6, "unique": 4}
    assert r["duplicated"] is True
    assert r["shared"]["pair_switch"]["keys"] == 2
    assert r["deps"]["c1"] == {"pair": 4, "pair_switch": 4}
    assert r["deps"]["d1"] == {"pair": 1, "point": 2}
    users = {tuple(x["key"][:2]): x["users"] for x in r["shared"]["pair"]["examples"]}
    assert users[(1, 2)] == ["c1", "d3"] and users[(0, 5)] == ["d1", "d2"]


def test_different_switch_not_shared():
    r = _report(_spec([_contact("c1", [0, 1], [2, 3]), _contact("c2", [1, 0], [3, 9], r0=0.6)]))
    assert r["kinds"]["pair"] == {"requested": 8, "unique": 6}       # 几何距离仍可共用
    assert r["kinds"]["pair_switch"] == {"requested": 8, "unique": 8}  # 开关函数参数不同,不共用


def test_self_pair_skipped():
    r = _report(_spec([_contact("c1", [0, 1], [1, 2])]))
    assert r["kinds"]["pair"]["requested"] == 3  # (1,1) 自对跳过


def test_no_duplicates_no_cse_key():
    spec = _spec([_dist("d1", 0, 5), _dist("d2", 1, 2)])
    r = _report(spec)
    assert r["duplicated"] is False and r["shared"] == {}
    out = force_region.export(copy.deepcopy(spec), fuse=True)
    assert "cse" not in out["explain"]


def test_duplicates_reported_in_explain_only():
    spec = _spec([_dist("d1", 0, 5), _dist("d2", 5, 0)])
    out = force_region.export(copy.deepcopy(spec), fuse=True)
    assert out["explain"]["cse"]["kinds"]["pair"] == {"requested": 2, "unique": 1}


def test_registered_terms_counted():
    name = "test_cse_op"

    def terms(params, ctx):
        return [("pair", (min(params["i"], params["j"]), max(params["i"], params["j"]), bool(ctx["pbc"])))]

    reg.register_operator(name, dict(
        kind=reg.KIND_FORCE, domain="PerPair",
        params={"i": ("int", lambda v: v >= 0), "j": ("int", lambda v: v >= 0)},
        inputs=(("positions", "t"),), outputs=(("forces", "t", "atomic_add"),), effects=("Read", "AtomicAdd"),
        accumulation="atomic", records=(), cutoff_box=False, shared_terms=terms,
        oracle=lambda p, x, **k: {"energy": 0.0, "forces": np.zeros_like(x), "records": {}}))
    try:
        op = {"name": "x1", "type": name, "kind": "force_provider", "params": {"i": 5, "j": 0},
              "inputs": [{"buffer": "positions", "epoch": "t"}],
              "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
        r = _report(_spec([_dist("d1", 0, 5), op]))
        assert r["kinds"]["pair"] == {"requested": 2, "unique": 1}
        assert r["shared"]["pair"]["examples"][0]["users"] == ["d1", "x1"]
    finally:
        reg.unregister_operator(name)
