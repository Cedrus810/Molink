"""运行中替换模块的 Python 侧(docs/DESIGN_2026-12-23_REPLACE_MODULE.md);插件的验收在 experiments/2026-12-23_replace_module。"""
import json
import os
import types

import numpy as np
import pytest

from molink.forces.replace import ReplaceError, replace_module


class _Force:
    def __init__(self, config, bad=(), status=""):
        self.lib, self.cfg, self.bad, self.status, self.calls = "/a.so", json.dumps(config), bad, status, []
        self.energy = 1.0

    getModuleLibrary = lambda self, m: self.lib  # noqa: E731
    getModuleConfig = lambda self, m: self.cfg  # noqa: E731
    getForceGroup = lambda self: 1  # noqa: E731
    getModuleEnergies = lambda self, c: [self.energy]  # noqa: E731
    getNumModules = lambda self: 1  # noqa: E731
    getModuleObserveOnly = lambda self, m: False  # noqa: E731
    getModuleInputs = getModuleOutputs = lambda self, m: ()  # noqa: E731
    getModuleProducesForces = lambda self, m: True  # noqa: E731
    checkModuleStatuses = lambda self, c: 0  # noqa: E731

    def replaceModule(self, c, m, lib, cfg):
        self.calls.append((lib, json.loads(cfg)))
        if lib in self.bad:
            raise Exception("cannot load module")
        self.lib, self.cfg = lib, cfg
        self.energy = float(json.loads(cfg).get("e", 1.0))
        return self.status


class _Context:
    def getState(self, **_k):
        q = lambda v: types.SimpleNamespace(_value=v)  # noqa: E731
        return types.SimpleNamespace(getPotentialEnergy=lambda: q(0.0), getForces=lambda asNumpy: q(np.zeros((2, 3))))


def test_config_and_status():
    f = _Force({"e": 1.0, "tag": "t"}, status="module 0: overflow")
    r = replace_module(_Context(), f, 0, config={"e": 2.0})
    assert json.loads(f.cfg) == {"e": 2.0, "tag": "t"} and r["old_status"] == "module 0: overflow" and r["old"]["config"]["e"] == 1.0
    with pytest.raises(ValueError, match="nothing to replace"):
        replace_module(_Context(), f)


def test_failures_keep_the_old_module():
    f = _Force({"e": 1.0}, bad=("/bad.so",))
    with pytest.raises(ReplaceError, match="old one keeps running"):
        replace_module(_Context(), f, 0, library="/bad.so")
    with pytest.raises(ReplaceError, match="old one is back"):
        replace_module(_Context(), f, 0, config={"e": 1e999})
    assert json.loads(f.cfg) == {"e": 1.0} and f.lib == "/a.so" and len(f.calls) == 3
    with pytest.raises(ReplaceError, match="no replaceModule"):
        replace_module(_Context(), object())


class _Observed(_Force):
    """0:进合力;1:只观测,读 0 写的缓冲。只观测的模块不执行时能量为 NaN、取力报错(同插件)。"""

    def __init__(self, cfgs):
        self.m, self.observed, self.calls = [["/a.so", json.dumps(c)] for c in cfgs], False, []

    getModuleLibrary = lambda self, m: self.m[m][0]  # noqa: E731
    getModuleConfig = lambda self, m: self.m[m][1]  # noqa: E731
    getNumModules = lambda self: 2  # noqa: E731
    getModuleObserveOnly = lambda self, m: m == 1  # noqa: E731
    getModuleOutputs = lambda self, m: ("edges",) if m == 0 else ()  # noqa: E731
    getModuleInputs = lambda self, m: ("edges",) if m == 1 else ()  # noqa: E731

    def observe(self, c):
        self.observed = True

    def _value(self, m, key):
        own = json.loads(self.m[m][1]).get(key, 1.0)
        return own if m == 0 else own * json.loads(self.m[0][1]).get("edge", 1.0)

    def getModuleEnergies(self, c):
        return [self._value(0, "e"), self._value(1, "e") if self.observed else float("nan")]

    def getModuleForces(self, c, m):
        if m == 1 and not self.observed:
            raise Exception("it did not run in the last force evaluation")
        return [self._value(m, "f")] * 6

    def replaceModule(self, c, m, lib, cfg):
        self.m[m], self.observed = [lib, cfg], False
        self.calls.append(m)
        return ""


def test_observe_only_modules_are_tried():
    inf = float("inf")
    for m, bad in ((1, {"e": inf}), (1, {"f": inf}), (0, {"edge": inf})):
        f = _Observed([{}, {}])
        with pytest.raises(ReplaceError, match="old one is back"):
            replace_module(_Context(), f, m, config=bad)
        assert f.calls == [m, m] and f.m[m][1] == "{}"
    f = _Observed([{}, {}])
    replace_module(_Context(), f, 1, config={"e": 2.0})
    assert f.observed and json.loads(f.m[1][1]) == {"e": 2.0}
    replace_module(_Context(), f, 1, config={"e": inf}, trial=False)   # 不试算时照旧直接换上
    assert not f.observed


def test_model_must_fit(tmp_path):
    base = {"format": "molink.jaxmlp/1", "form": "edges", "n_atoms": 3, "periodic": True, "rcut_nm": 0.5, "globals": [], "quantities": ["virial"]}
    for k, change in {"a": {}, "ok": {"rcut_nm": 0.4}, "n": {"n_atoms": 4}, "q": {"quantities": []}, "g": {"globals": ["lam"]}}.items():
        (tmp_path / k).mkdir(); (tmp_path / k / "meta.json").write_text(json.dumps({**base, **change}))
    f = _Force({"executable": f"{tmp_path}/a/model.pjrt", "meta": f"{tmp_path}/a/meta.json", "plugin": "/p.so"})
    for k, msg in (("n", "n_atoms 3 -> 4"), ("q", "without virial"), ("g", "globals")):
        with pytest.raises(ReplaceError, match=msg):
            replace_module(_Context(), f, 0, model_dir=str(tmp_path / k))
    assert not f.calls
    replace_module(_Context(), f, 0, model_dir=str(tmp_path / "ok"))
    assert json.loads(f.cfg) == {"executable": f"{tmp_path}/ok/model.pjrt", "meta": f"{tmp_path}/ok/meta.json", "plugin": "/p.so"}
    with pytest.raises(ValueError, match="not a jax_mlp"):
        replace_module(_Context(), _Force({"e": 1.0}), 0, model_dir=str(tmp_path / "ok"))


class _Stateful(_Force):
    """一个 Context 一个实例;状态是字符串。mk:新实例。试算(取能量)会往状态里添一笔。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.state, self.generation, self.shared = b"", 1, ("/a.so", json.dumps(cfg))

    getModuleConfig = lambda self, m: self.shared[1]  # noqa: E731  别的 Context 最后写的
    getModuleLibrary = lambda self, m: self.shared[0]  # noqa: E731
    getModuleStateFormat = lambda self, c, m: json.loads(self.cfg).get("format", "")  # noqa: E731
    getModuleState = lambda self, c, m: self.state  # noqa: E731

    def getModuleInfo(self, c, m):
        return json.dumps({"library": self.lib, "config": self.cfg, "generation": self.generation})

    def setModuleState(self, c, m, fmt, data):
        if fmt not in json.loads(self.cfg).get("takes", [json.loads(self.cfg).get("format")]):
            raise Exception("cannot read " + fmt)
        self.state = data

    def replaceModule(self, c, m, lib, cfg):
        self.state, self.generation, self.shared = b"", self.generation + 1, (lib, cfg)
        return super().replaceModule(c, m, lib, cfg)

    def getModuleEnergies(self, c):
        self.state += b"."
        return [self.energy]


@pytest.fixture
def stateful(monkeypatch):
    from molink.forces import lifecycle
    f = _Stateful({"e": 1.0, "format": "h/1"})
    f.state = b"abc"
    monkeypatch.setattr(lifecycle, "_modules", lambda c: [(0, f, 0)])
    return f


def test_state_is_carried_and_the_trial_leaves_no_trace(stateful):
    r = replace_module(_Context(), stateful, 0, config={"e": 2.0, "format": "h/2", "takes": ["h/1", "h/2"]})
    assert stateful.state == b"abc" and r["state"] == "h/1" and r["generation"] == 2
    r = replace_module(_Context(), stateful, 0, config={"e": 3.0, "format": "other/1"}, state="fresh")
    assert stateful.state == b"" and r["state"] is None


def test_refused_state_and_failed_trial_bring_the_old_state_back(stateful):
    with pytest.raises(ReplaceError, match="does not take the state 'h/1'"):
        replace_module(_Context(), stateful, 0, config={"e": 2.0, "format": "other/1"})
    assert stateful.state == b"abc" and json.loads(stateful.cfg)["e"] == 1.0
    with pytest.raises(ReplaceError, match="old one is back"):
        replace_module(_Context(), stateful, 0, config={"e": float("inf"), "format": "h/1"})
    assert stateful.state == b"abc" and json.loads(stateful.cfg)["e"] == 1.0


def test_what_this_context_runs_not_what_the_force_says(stateful):
    """另一个 Context 换过模块:Force 上写的是新的,这个 Context 换不成时要回到它自己的。"""
    stateful.shared = ("/other.so", json.dumps({"e": 9.0}))
    with pytest.raises(ReplaceError, match="old one is back"):
        replace_module(_Context(), stateful, 0, config={"e": float("inf"), "format": "h/1"})
    assert stateful.lib == "/a.so" and json.loads(stateful.cfg)["e"] == 1.0


def _spec(tmp_path, items):
    from molink import compose
    return compose.load_spec({"molink_compose": 1, "components": [{"id": k, "manifest": "jax_mlp", "instance": {"model_dir": f"{tmp_path}/{k}", "periodic": True, "force_group": 1}}
                                                                  for k in "ab"], "replace": items})


def test_scheduled_replacements(tmp_path, monkeypatch):
    from molink.compose import replacing
    from molink.forces import quantities, replace
    base = {"format": "molink.jaxmlp/1", "form": "edges", "n_atoms": 3, "periodic": True, "rcut_nm": 0.5}
    for k, change in {"a": {}, "b": {}, "c": {}, "d": {}, "v": {"form": "shared_vec"}}.items():
        (tmp_path / k).mkdir(); (tmp_path / k / "meta.json").write_text(json.dumps({**base, **change})); (tmp_path / k / "model.pjrt").write_text("")

    class F(_Force):
        getNumModules = lambda self: 2  # noqa: E731
        getModuleConfig = lambda self, m: json.dumps({"executable": "x", "meta": f"{tmp_path}/{'ab'[m]}/meta.json"})  # noqa: E731
    f, did = F({}), []
    monkeypatch.setattr(quantities, "_forces", lambda s: [f])
    monkeypatch.setattr(replace, "replace_module", lambda c, force, m, model_dir, **kw: did.append((m, os.path.basename(model_dir), kw)) or {"old_status": ""})
    ctx = types.SimpleNamespace(getSystem=lambda: None)
    items = [{"at": 40, "component": "a", "model_dir": "d"}, {"at": 20, "component": "b", "model_dirs": [f"{tmp_path}/v", f"{tmp_path}/c"]}]
    items[0]["model_dir"] = f"{tmp_path}/d"
    r = replacing.Replacer(ctx, _spec(tmp_path, items))
    assert r.at(20).startswith("b -> ") and did == [(1, "c", {})] and [x["at"] for x in r.record()] == [20]   # v 的形式不合,取 c
    done = r.record()
    later = replacing.Replacer(ctx, _spec(tmp_path, items[1:]))   # 恢复点之后的可以改
    later.resume(30, done)
    assert did[-1] == (1, "c", {"trial": False, "state": "fresh"}) and later.record() == done
    for bad in (items[:1], [{**items[1], "at": 10}]):
        with pytest.raises(ValueError, match="only replacements after the resume point"):
            replacing.Replacer(ctx, _spec(tmp_path, bad)).resume(30, done)
    with pytest.raises(ValueError, match="no export fits"):
        replacing.Replacer(ctx, _spec(tmp_path, [{"at": 5, "component": "a", "model_dir": f"{tmp_path}/v"}]))
    for bad, msg in (({"at": 0, "component": "a", "model_dir": "x"}, "step >= 1"), ({"at": 5, "component": "z", "model_dir": "x"}, "no component"),
                     ({"at": 5, "component": "a"}, "needs at")):
        with pytest.raises(ValueError, match=msg):
            _spec(tmp_path, [bad])
