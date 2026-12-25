"""molink sdk 的 CPU 部分(docs/SDK_MODULE_GUIDE.md);编译与 GPU 验收在 experiments/2026-12-23_sdk。"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from molink import sdk


def test_new_writes_a_template(tmp_path):
    d = sdk.new("my_force", str(tmp_path / "m"))
    assert sorted(os.listdir(d)) == sorted(sdk.FILES)
    text = "".join(open(os.path.join(d, f)).read() for f in sdk.FILES)
    assert "@NAME@" not in text and "@CLASS@" not in text and "MOLINK_MODULE(MyForce)" in text
    with pytest.raises(ValueError, match="not empty"):
        sdk.new("my_force", d)
    for bad in ("My", "1a", "a-b", ""):
        with pytest.raises(ValueError, match="lower-case"):
            sdk.new(bad, str(tmp_path / "x"))
    with pytest.raises(ValueError, match="expected one"):
        sdk.library(d)
    ref = sdk.load_reference(d)
    cases = ref.cases()
    assert len({json.dumps(c["config"]) for c in cases}) == len(cases)   # 共用状态的错误才看得出来


def test_particles_template(tmp_path):
    """每粒子参数 + 表的模板:参照能量与直接写的样条一致,体系能变成 module_graph 的实例。"""
    from molink.forces.entries import module_graph
    d = sdk.new("site", str(tmp_path / "s"), "particles")
    text = "".join(open(os.path.join(d, f)).read() for f in sdk.FILES)
    assert "@NAME@" not in text and "@CLASS@" not in text and "MOLINK_MODULE(Site)" in text and "particle_params" in text
    ref = sdk.load_reference(d)
    cases = ref.cases()
    assert len({json.dumps(sdk.known(c)) for c in cases}) == len(cases)
    for c in cases:
        x, p, t, box, h = c["positions"], c["per_particle"]["values"], c["tables"][0]["values"], c["box"], c["config"]["spacing"]
        want = 0.0
        for i in range(len(x)):
            v = x[i] - p[i, 1:]
            if box is not None:
                s = v @ np.linalg.inv(box); v = (s - np.round(s)) @ box
            u = np.linalg.norm(v) / h
            k = int(u); q = u - k
            assert k <= len(t) - 4   # 都在表的范围里
            want += p[i, 0] * np.dot([(1 - q) ** 3, 3 * q ** 3 - 6 * q ** 2 + 4, -3 * q ** 3 + 3 * q ** 2 + 3 * q + 1, q ** 3], t[k:k + 4]) / 6
        assert ref.energy(x, box, sdk.known(c), {"site_scale": 2.0}) == pytest.approx(2 * want, rel=1e-12)
        m = module_graph.parse(json.loads(json.dumps(sdk.instance("/x.so", c, ref.GLOBALS))), len(x))["modules"][0]
        assert m["per_particle"][0] == ["k", "x0", "y0", "z0"] and np.array_equal(m["per_particle"][1], p) and np.array_equal(m["tables"][0][1], t)
    with pytest.raises(ValueError, match="kind must be"):
        sdk.new("x", str(tmp_path / "x"), "pairs")


def test_expected_forces_virial_and_noise(tmp_path):
    ref = sdk.load_reference(sdk.new("t", str(tmp_path / "t")))
    c = ref.cases()[2]
    x, box, g = np.asarray(c["positions"], np.float32).astype(float), np.asarray(c["box"]), {"t_scale": 1.0}
    w = sdk.expected(ref.energy, c["positions"], box, c["config"], g, virial=True)
    F, V = np.zeros_like(x), np.zeros((3, 3))
    for i, j, r0, k in c["config"]["bonds"]:
        s = (x[j] - x[i]) @ np.linalg.inv(box); s -= np.round(s)
        d = s @ box; r = np.linalg.norm(d); u = k * (r - r0) / r * d
        F[i] += u; F[j] -= u; V += np.outer(s, u)
    assert np.abs(w["forces"] - F).max() < w["force_tol"] < 1e-3 * np.abs(F).max()
    assert np.abs(w["virial"] - V).max() < w["virial_tol"] < 1e-2 * np.abs(V).max()
    loose = sdk.expected(ref.energy, c["positions"], box, c["config"], g, {"force": 5.0})
    assert loose["force_tol"] == 5.0 and loose["energy_tol"] == w["energy_tol"]


def test_json_parser_of_the_header(tmp_path):
    cxx = os.path.join(sys.prefix, "bin", "x86_64-conda-linux-gnu-c++")
    inc = [p for p in (os.path.join(sys.prefix, "targets", "x86_64-linux", "include"), os.path.join(sys.prefix, "include")) if os.path.isfile(os.path.join(p, "cuda_runtime.h"))]
    if not os.path.isfile(cxx) or not inc:
        pytest.skip("no conda compiler or CUDA headers in this environment")
    (tmp_path / "t.cpp").write_text(r'''
#include "molink/module.hpp"
#include <iostream>
int main(int n, char** v) {
    try {
        auto j = molink::Json::parse(v[1]);
        std::cout << j["a"][1].number() << "|" << j["s"].str() << "|" << j["o"]["k"].boolean() << "|" << j["a"].size() << "|" << j["e"].size() << "|" << j["i"].integer();
    } catch (const std::exception& e) { std::cout << "error: " << e.what(); }
}''')
    exe = str(tmp_path / "t")
    subprocess.run([cxx, "-std=c++17", "-I" + os.path.join(sdk.ROOT, "sdk", "include"), "-I" + inc[0], "-c", str(tmp_path / "t.cpp"), "-o", exe + ".o"], check=True)
    subprocess.run([cxx, exe + ".o", "-o", exe, "-Wl,--unresolved-symbols=ignore-all"], check=True)
    run = lambda s: subprocess.run([exe, s], capture_output=True, text=True).stdout  # noqa: E731
    d = {"a": [1, -2.5e-3, None], "s": "键 \"x\"\\\n😀", "o": {"k": True}, "e": [], "i": 7}
    assert run(json.dumps(d)) == run(json.dumps(d, ensure_ascii=False)) == "-0.0025|" + d["s"] + "|1|3|0|7"
    for bad in ("", "{", '{"a": 1,}', '{"a": nan}', '{"a": 1} x', '{"a" 1}', '{"s": "\\u12"}', "[" * 100, json.dumps({**d, "i": 1.5}), json.dumps({**d, "a": 3}), '{"a": [1]}'):
        assert "error: " in run(bad), bad
