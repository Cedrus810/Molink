"""计划缓存(P2.5)与标定缺项检查(P2.4),2026-12-16;用户对 P2.1–P2.5 说"开干"。"""
import copy
import json
import os
import time

import numpy as np

from kernelcraft.runtime import force_region

from test_cv_group import _mixed_ops, _refs, _spec


def _ops_files(tmp_path, x):
    ref = _refs(x)["r3"]
    np.save(tmp_path / "ref.npy", ref)
    ops = [o for o in _mixed_ops() if o["name"] in ("d1", "d2", "r3")]
    for o in ops:
        if o["name"] == "r3":
            o["params"]["ref_file"] = "ref.npy"
    return ops


def test_cache_hit_and_invalidation(tmp_path):
    spec, x = _spec([])
    spec, x = _spec(_ops_files(tmp_path, x))
    cp = str(tmp_path / "plan.cache.json")
    logs = []
    r1, i1 = force_region.cached_export(copy.deepcopy(spec), cp, base_dir=str(tmp_path), log=logs.append, cse=True)
    assert i1["action"] == "exported" and i1["reason"] == "没有缓存"
    r2, i2 = force_region.cached_export(copy.deepcopy(spec), cp, base_dir=str(tmp_path), log=logs.append, cse=True)
    assert i2["action"] == "loaded" and json.dumps(r2, sort_keys=True) == json.dumps(r1, sort_keys=True)
    # 选项变了
    _r, i3 = force_region.cached_export(copy.deepcopy(spec), cp, base_dir=str(tmp_path), log=logs.append, cse=False)
    assert i3["action"] == "exported" and "options" in i3["reason"]
    # 引用的文件变了(内容与 mtime)
    time.sleep(0.01)
    np.save(tmp_path / "ref.npy", np.load(tmp_path / "ref.npy") + 0.01)
    _r, i4 = force_region.cached_export(copy.deepcopy(spec), cp, base_dir=str(tmp_path), log=logs.append, cse=False)
    assert i4["action"] == "exported" and "files" in i4["reason"] and "ref.npy" in i4["reason"]
    # spec 变了
    spec2 = copy.deepcopy(spec)
    spec2["operators"][0]["params"]["k"] = 7.0
    _r, i5 = force_region.cached_export(spec2, cp, base_dir=str(tmp_path), log=logs.append, cse=False)
    assert i5["action"] == "exported" and "spec" in i5["reason"]
    # 编译器源码"变了"(改键里记录的 mtime 模拟)
    data = json.load(open(cp))
    k0 = next(iter(data["key"]["compiler"]))
    data["key"]["compiler"][k0][1] -= 1
    json.dump(data, open(cp, "w"))
    _r, i6 = force_region.cached_export(spec2, cp, base_dir=str(tmp_path), log=logs.append, cse=False)
    assert i6["action"] == "exported" and "compiler" in i6["reason"] and k0 in i6["reason"]
    # 坏文件:照常重新导出
    open(cp, "w").write("{")
    _r, i7 = force_region.cached_export(spec2, cp, base_dir=str(tmp_path), log=logs.append, cse=False)
    assert i7["action"] == "exported" and "读不了" in i7["reason"]
    assert os.path.isfile(cp)


def test_missing_kernels_generic():
    from kernelcraft.analysis import calib_cache, cost

    class FakeLib:
        def __init__(self, ok):
            self.ok = ok

        def call(self, name, *a):
            if name == "kc_kernel_info" and a[0] not in self.ok:
                raise RuntimeError("unknown id")
            if name == "kc_microbench" and a[0] not in {cost._MB[n][0] for n, i in cost.KERNEL_IDS.items()
                                                       if i in self.ok and n in cost._MB}:
                raise RuntimeError("unknown kind")

    allk = set(cost.KERNEL_IDS.values())
    consts = {"kernels": {n: {} for n in cost._MB if n not in ("cvg", "cvb")}}
    assert calib_cache.missing_kernels(FakeLib(allk), consts) == ["cvg", "cvb"]
    old = allk - {cost.KERNEL_IDS["cvg"], cost.KERNEL_IDS["cvb"]}
    assert calib_cache.missing_kernels(FakeLib(old), consts) == []
