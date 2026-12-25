"""molink.jaxmlp.vendor(2026-12-22,D2):厂商库清单的读写、缺环境变量 / 缺库的提示、换库路径。不需要 GPU 与 cuequivariance。"""
import json
import os

import pytest

from molink.jaxmlp import cueq, vendor

ENV = {"CUEQUIVARIANCE_OPS_U1D_ALGOS": "4"}


def _model(d, manifest=True, libs=True):
    lib = d / "net" / "lib"
    lib.mkdir(parents=True)
    pre, ops = [str(lib / "libnvrtc.so.12"), str(lib / "libcue_ops.so")], str(lib / "libcue_ops_jax.so")
    for p in [*pre, ops] if libs else []:
        open(p, "w").close()
    m = d / "model"
    m.mkdir()
    plan = {"name": "p0", "scalars": [1, 2, 3, 4, 5], "arrays": {n: [] for n in cueq.ARRAY_NAMES}, "tail": 0, "handle_at_export": 0}
    cueq.write_plans(str(m / cueq.PLANS_FILE), pre, ops, [plan])
    json.dump({"format": "molink.jaxmlp/2", "cueq_plans": cueq.PLANS_FILE, "preload": pre, "versions": {"cuequivariance": "0.10.0"},
               "custom_calls": [{"library": ops}]}, open(m / "meta.json", "w"))
    if manifest:
        vendor.write(str(m), [vendor.cueq_entry(pre, ops, {"cuequivariance": "0.10.0"})])
    return str(m)


@pytest.mark.parametrize("manifest", [True, False])  # False = 2026-12-22 之前导出的模型
def test_env_and_library_problems(tmp_path, manifest):
    m = _model(tmp_path, manifest)
    assert vendor.problems(m, ENV) == []
    for env in ({}, {"CUEQUIVARIANCE_OPS_U1D_ALGOS": "8"}):
        (p,) = vendor.problems(m, env)
        assert "CUEQUIVARIANCE_OPS_U1D_ALGOS=4" in p and "run script" in p
    os.remove(tmp_path / "net" / "lib" / "libcue_ops.so")
    (p,) = vendor.problems(m, ENV)
    assert p.endswith("library not found: " + str(tmp_path / "net" / "lib" / "libcue_ops.so"))


def test_warns_once_and_never_sets_the_variable(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CUEQUIVARIANCE_OPS_U1D_ALGOS", raising=False)
    monkeypatch.setattr(vendor, "_warned", set())
    m = _model(tmp_path)
    vendor.warn(m)
    vendor.warn(m)
    assert capsys.readouterr().err.count("CUEQUIVARIANCE_OPS_U1D_ALGOS=4") == 1
    assert "CUEQUIVARIANCE_OPS_U1D_ALGOS" not in os.environ


def test_model_without_vendor_ops(tmp_path):
    json.dump({"format": "molink.jaxmlp/1"}, open(tmp_path / "meta.json", "w"))
    assert vendor.read(str(tmp_path)) == [] and vendor.problems(str(tmp_path), {}) == []


@pytest.mark.parametrize("manifest", [True, False])
def test_localize(tmp_path, manifest):
    m, dst, net, loc = _model(tmp_path, manifest), str(tmp_path / "copy"), str(tmp_path / "net"), str(tmp_path / "local")
    before = open(os.path.join(m, cueq.PLANS_FILE)).read()
    assert vendor.main(["localize", m, dst, "--map", f"{net}={loc}"]) == 0
    after = open(os.path.join(dst, cueq.PLANS_FILE)).read()
    assert after == before.replace(net + "/", loc + "/") and open(os.path.join(m, cueq.PLANS_FILE)).read() == before
    assert vendor.read(dst)[0]["ops_library"] == loc + "/lib/libcue_ops_jax.so"
    assert len(vendor.problems(dst, ENV)) == 3   # 本地盘上还没有这三个库
    with pytest.raises(FileExistsError):
        vendor.localize(m, dst, {net: loc})
