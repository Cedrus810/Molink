"""molink.compose(2026-12-22,D5;docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md):配置、静态契约、决策、
缓存。不用 GPU,也不建 MOLINKForce(module_graph.build 换成桩);真模型端到端在 experiments/2026-12-22_compose/d5。"""
import json
import os

import pytest
import yaml

mm = pytest.importorskip("openmm")
from molink import compose  # noqa: E402
from molink.compose import decide, graph  # noqa: E402

N = 12


def _system():
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    return s


def _model(root, name, form, rc=0.5, cap=100, **kw):
    d = root / f"{name}_{form}"
    d.mkdir()
    meta = {"format": "molink.jaxmlp/1", "form": form, "model": name, "model_config": {}, "n_atoms": N, "periodic": True,
            "symbols": ["C"] * N, "globals": [], "globals_default": [], "matmul_precision": "highest", "rcut_nm": rc,
            "pair_capacity": cap, **kw}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "model.pjrt").write_text("x")
    return str(d)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    for v, f in (("MOLINK_JAX_MLP_LIB", "jax.so"), ("MOLINK_PJRT_PLUGIN", "pjrt.so"), ("MOLINK_EDGE_BUILDER_LIB", "eb.so")):
        (tmp_path / f).write_text("x")
        monkeypatch.setenv(v, str(tmp_path / f))
    monkeypatch.setenv("MOLINK_COMPOSE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(decide, "device_identity", lambda: {"gpu_name": "stub", "driver_version": "1"})
    built = []
    from molink.forces.entries import module_graph
    monkeypatch.setattr(module_graph, "build", lambda inst, system: built.append(inst) or [mm.CustomExternalForce("0")])
    return tmp_path, built


def _spec(*models, execution=None, **kw):
    return {"molink_compose": 1, "execution": execution or {}, **kw,
            "components": [{"id": f"m{k}", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": list(d)}}
                           for k, d in enumerate(models)]}


def _forms(root, name, **kw):
    return [_model(root, name, f, **kw) for f in ("edges", "shared_edges", "shared_vec")]


def test_static_contract_refuses_different_cutoffs_before_any_context(env, monkeypatch):
    """C1:没声明 accepts_superset 的 0.4 模型接 0.5 的边表,在建 Context 之前被 HamiltonianIR 拒绝并点名 rcut_nm。"""
    root, built = env
    a, b = _model(root, "a", "shared_vec", 0.5), _model(root, "b", "shared_vec", 0.4)
    monkeypatch.setattr(mm, "Context", lambda *x, **k: pytest.fail("a Context was created"))
    with pytest.raises(ValueError, match=r"b_shared_vec\) requires rcut_nm = 0.4, module 0 \(edge_builder\) gives 0.5"):
        compose.build(_spec([a], [b], execution={"edge_sharing": "vectors"}), _system())
    assert not built
    c = _model(root, "c", "shared_vec", 0.4, accepts_superset=True)
    _f, plan = compose.build(_spec([a], [c], execution={"edge_sharing": "vectors", "concurrency": True}), _system())
    (g,) = plan["model_groups"]
    assert g["sharing"] == "vectors" and g["concurrent"] and g["module_graph"]["modules"][0]["config"]["rcut_nm"] == 0.5
    assert [m["config"].get("role") for m in g["module_graph"]["modules"]] == [None, None, None, "backward"]
    # 模型 cutoff 比生产者大:超集也不行
    inst = graph.build([{"id": "x", "variants": {"shared_vec": {"dir": c, "meta": json.load(open(c + "/meta.json"))}}}], "vectors",
                       False, {"jax": "j", "pjrt": "p", "edge_builder": "e"})
    inst["modules"][0]["config"]["rcut_nm"] = 0.35
    (msg,) = graph.contract_problems(inst, N, True)
    assert "requires rcut_nm = 0.4" in msg and "gives 0.35" in msg
    # 梯度没人汇总
    inst["modules"][0]["config"]["rcut_nm"] = 0.4
    inst["modules"].pop()
    (msg,) = graph.contract_problems(inst, N, True)
    assert "exactly once" in msg


def test_regions_share_one_edge_list(env):
    """几个区域模型共用一张边表:邻居表只含这些区域的原子;少一个原子就拒绝;重叠处的总权重写进报告。"""
    from molink.jaxmlp.region import ranges
    root, _ = env

    def model(name, atoms):
        return _model(root, name, "shared_vec", region={"atoms": atoms}, region_atoms=ranges(atoms), accepts_superset=True, model_pair_capacity=50)
    a, b, whole = model("a", [0, 1, 2, 3]), model("b", [8, 3, 2, 7]), _model(root, "w", "shared_vec")
    ex = {"edge_sharing": "vectors", "concurrency": False}
    _f, plan = compose.build(_spec([a], [b], execution=ex), _system())
    inst = plan["model_groups"][0]["module_graph"]
    nl = inst["modules"][0]["neighbor_lists"][0]
    assert nl["group_a"] == [0, 1, 2, 3, 7, 8] and graph.contract_problems(inst, N, True) == []
    assert plan["region_overlaps"] == {"models": ["m0", "m1"], "n_atoms": 2, "weights": [[2.0, 2]]}
    assert "overlap in 2 atoms; total model weight there: 2 on 2 atoms" in compose.plan_text(plan)
    for bad in ([0, 1, 2, 3, 7], [0, 1, 2, 7, 8]):
        nl["group_a"] = bad
        assert any("requires atoms = 2-3,7-8" in m and f"gives {ranges(bad)}" in m for m in graph.contract_problems(inst, N, True))
    _f, plan = compose.build(_spec([a], [whole], execution=ex), _system())   # 有一个模型要全部原子:边表是全体系的
    assert plan["model_groups"][0]["module_graph"]["modules"][0]["neighbor_lists"][0]["group_a"] == "all" and "region_overlaps" not in plan


def test_buffer_stats_are_wired_to_the_shared_vectors(env, monkeypatch):
    root, _ = env
    monkeypatch.setenv("MOLINK_BUFFER_STATS_LIB", "/bs.so")
    a, b, h = _forms(root, "a"), _forms(root, "b"), {"min": 0, "max": 0.5, "bins": 50}
    bs = {"every": 10, "items": [{"of": "edge_lengths", "histogram": h}, {"of": "edge_gradients", "component": "m1"}]}
    spec = compose.load_spec(_spec(a, b, execution={"concurrency": False}, buffer_stats=bs))
    assert compose.load_spec(spec) == spec and [i["name"] for i in spec["buffer_stats"]["items"]] == ["edge_lengths", "edge_gradients_m1"]
    _f, plan = compose.build(spec, _system())
    (g,) = plan["model_groups"]
    inst = g["module_graph"]
    assert g["sharing"] == "vectors" and "shared edge vectors" in g["unavailable"]["none"] and "shared edge vectors" in g["unavailable"]["edges"]
    x, y = inst["modules"][-2:]
    assert x["inputs"] == ["evec", "ecount"] and y["inputs"] == ["gvec_1", "ecount"] and x["observe_only"] and x["library"] == "/bs.so"
    assert x["config"]["rows"] == 100 and x["config"]["histogram"] == h and graph.contract_problems(inst, N, True) == []
    x["config"]["edge_set"] = "other"
    assert any("buffer_stats edge_lengths) requires edge_set = other" in m for m in graph.contract_problems(inst, N, True))
    assert "buffer statistics every 10: edge_lengths, edge_gradients_m1" in compose.plan_text(plan)
    both = _spec(a, b, committee={"every": 20}, buffer_stats={"items": bs["items"]})
    assert compose.load_spec(both)["buffer_stats"]["every"] == 20
    for change, msg in (({"committee": {"every": 20}, "buffer_stats": bs}, "share one schedule"),
                        ({"buffer_stats": {"items": bs["items"]}}, "needs 'every'"),
                        ({"buffer_stats": {"every": 5, "items": [{"of": "edge_gradients"}]}}, "component must be one of"),
                        ({"buffer_stats": {"every": 5, "items": [{"of": "edge_lengths"}] * 2}}, "its own name"),
                        ({"buffer_stats": {"every": 5, "items": [{"of": "edge_lengths", "histogram": {**h, "max": 0}}]}}, "min < max")):
        with pytest.raises(ValueError, match=msg):
            compose.load_spec(_spec(a, b, **change))
    monkeypatch.delenv("MOLINK_BUFFER_STATS_LIB")
    with pytest.raises(ValueError, match="needs its module library"):
        compose.build(spec, _system())


def test_molink_run_samples_and_writes_buffer_stats(tmp_path, monkeypatch):
    """按 every 取样,存恢复点时写表;新开跑时清掉旧表。没有 GPU:取样和读数换成桩。"""
    from molink.cli import main
    from molink.forces import buffer_stats, hamiltonian
    seen = []
    monkeypatch.setattr(compose, "_buffer_groups", lambda items, groups: {})
    monkeypatch.setattr(hamiltonian, "observe", lambda c: seen.append(c.getStepCount()))
    monkeypatch.setattr(buffer_stats, "read", lambda c: {"edge_lengths": {"samples": len(seen), "mean": [0.3], "min": [float("nan")]}})
    ip = tmp_path / "spec.json"
    ip.write_text(json.dumps({**_demo_spec(), "buffer_stats": {"every": 30, "items": [{"of": "edge_lengths"}]}}))
    out = tmp_path / "o"
    out.mkdir()
    (out / "buffer_stats.json").write_text("old")
    argv = ["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(ip),
            "--driver", "molink.runtime.demo:build_force_provider_md", "--out", str(out)]
    assert main(argv + ["--total-steps", "80"]) == 0
    table = lambda: json.load(open(out / "buffer_stats.json"))  # noqa: E731
    assert seen == [30, 60] and table() == {"step": 80, "statistics": {"edge_lengths": {"samples": 2, "mean": [0.3], "min": [None]}}}
    assert main(argv + ["--total-steps", "120"]) == 0
    assert seen == [30, 60, 90, 120] and table()["step"] == 120
    assert [r.split(",")[0] for r in open(out / "events.csv").read().splitlines() if ",observe," in r] == ["30", "60", "90", "120"]


def test_auto_measures_caches_and_reuses(env, monkeypatch):
    root, built = env
    spec = _spec(_forms(root, "a"), _forms(root, "b"), schedule={"save": 50, "report": 10})
    speed = {("none", True): 1.3, ("edges", True): 1.0, ("vectors", True): 0.7, ("vectors", False): 0.8}
    calls = []

    def measure(system, forces_of, positions, box, platform, props):
        forces_of(system)
        inst = built[-1]
        eb = inst["modules"][0]["config"]
        k = ("vectors" if "vectors" in eb else "edges" if "edges" in eb else "none", inst["concurrent_modules"])
        calls.append(k)
        return [speed[k] + d for d in (-0.01, 0.0, 0.01)]
    monkeypatch.setattr(decide, "measure", measure)
    x = [[0.0, 0.0, 0.0]] * N
    s = _system()
    plan = compose.attach(spec, s, positions=x, workdir=str(root / "run"), log=lambda m: None)
    (g,) = plan["model_groups"]
    assert (g["sharing"], g["concurrent"], g["source"]) == ("vectors", True, "measured") and calls == list(speed)
    assert plan["schedule"] == {"report": 10, "save": 50} and "fastest vectors+concurrent" in compose.plan_text(plan)
    assert plan["system"]["added_nonbonded_cutoff_nm"] == 0.5 and s.getNumForces() == 2  # 邻居表来源 + 模型
    calls.clear()
    for wd in (str(root / "run"), None):  # 续跑读自己的记录;别的运行读设备缓存
        _f, p2 = compose.build(spec, _system(), workdir=wd)
        assert p2["model_groups"][0]["sharing"] == "vectors" and p2["model_groups"][0]["source"].startswith("cache ")
    os.utime(os.path.join(spec["components"][0]["instance"]["model_dirs"][0], "model.pjrt"), (1, 1))  # 模型变了:不用旧结果
    _f, p3 = compose.build(spec, _system())
    assert not calls and p3["model_groups"][0]["source"] == "default" and p3["model_groups"][0]["sharing"] == "none"
    assert "no positions" in p3["model_groups"][0]["why"]


def test_choose_prefers_simpler_within_spread_and_skips_failures():
    ms = {("none", True): [1.00, 1.02, 1.04], ("edges", True): [0.99, 1.01, 1.03], ("none", False): [2.0, 2.0, 2.0],
          ("edges", False): [2.0, 2.0, 2.0]}

    def run(s, c):
        if s == "vectors":
            raise RuntimeError("out of memory")
        return ms[(s, c)]
    d = decide.choose(list(ms) + [("vectors", True)], run, log=lambda m: None)
    assert (d["sharing"], d["concurrent"]) == ("none", True) and "simpler" in d["why"]
    assert d["failed"] == {"vectors+concurrent": "RuntimeError: out of memory"}
    with pytest.raises(RuntimeError, match="every option failed"):
        decide.choose([("vectors", True), ("vectors", False)], run, log=lambda m: None)


def test_unavailable_sharing_is_explained(env, monkeypatch):
    root, _ = env
    monkeypatch.delenv("MOLINK_EDGE_BUILDER_LIB")
    spec = _spec(_forms(root, "a"), [_model(root, "b", "edges"), _model(root, "b", "shared_edges")], execution={"concurrency": False})
    _f, plan = compose.build(spec, _system())
    (g,) = plan["model_groups"]
    assert g["sharing"] == "none" and "no edge_builder library" in g["unavailable"]["edges"]
    assert "m1 has no export of form shared_vec" in g["unavailable"]["vectors"]


def test_spec_errors(env):
    root, _ = env
    a = _model(root, "a", "edges")
    ok = _spec([a])
    for change, needle in (({"molink_compose": 2}, "must be 1"), ({"typo": 1}, "unknown keys"),
                           ({"execution": {"edge_sharing": "maybe"}}, "edge_sharing"), ({"components": []}, "non-empty"),
                           ({"components": ok["components"] * 2}, "own id"),
                           ({"components": [{**ok["components"][0], "kind": "observer"}]}, "not composed here")):
        with pytest.raises(ValueError, match=needle):
            compose.build({**ok, **change}, _system())
    other = _model(root, "z", "shared_vec", model_config={"seed": 2})
    with pytest.raises(ValueError, match="not the same model"):
        compose.build(_spec([a, other]), _system())


def _demo_spec():
    comp = lambda i, k, g: {"id": i, "manifest": "demo_harmonic", "instance": {"k": k, "force_group": g}}  # noqa: E731
    return {"molink_compose": 1, "components": [comp("a", 200.0, 3), comp("b", 200.0, 4)],
            "schedule": {"report": 20, "update": 25, "save": 40}}


def test_other_components(env):
    """非 jax_mlp 的组件照各自 manifest 的 builder 建,force_group 照实例。"""
    s = _system()
    plan = compose.attach(_demo_spec(), s)
    assert plan["force_indices"] == [0, 1] and [s.getForce(i).getForceGroup() for i in (0, 1)] == [3, 4]
    assert [c["admission"] for c in plan["components"]] == ["not_admitted"] * 2 and plan["model_groups"] == []


def test_molink_run_with_a_composition(tmp_path):
    """`molink run --manifest compose.yaml`:用组合配置里的 schedule;中断续跑与连续跑逐字相同;改了 schedule 拒绝续跑。"""
    from molink.cli import main
    ip = tmp_path / "spec.json"
    ip.write_text(json.dumps(_demo_spec()))
    argv = ["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(ip),
            "--driver", "molink.runtime.demo:build_force_provider_md"]
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert main(argv + ["--total-steps", "120", "--out", a]) == 0
    assert main(argv + ["--total-steps", "50", "--out", b]) == 0
    assert main(argv + ["--total-steps", "120", "--out", b]) == 0
    rows = open(os.path.join(a, "energies.csv")).read()
    assert rows == open(os.path.join(b, "energies.csv")).read()
    assert [int(r.split(",")[0]) for r in rows.strip().splitlines()[1:]] == [20, 40, 60, 80, 100, 120]
    assert json.load(open(os.path.join(a, "compose_plan.json")))["schedule"] == {"report": 20, "update": 25, "save": 40}
    ip.write_text(json.dumps({**_demo_spec(), "schedule": {"report": 20, "update": 30, "save": 40}}))
    was = {f: open(os.path.join(b, f), "rb").read() for f in os.listdir(b)}
    assert main(argv + ["--total-steps", "160", "--out", b]) == 1
    assert {f: open(os.path.join(b, f), "rb").read() for f in os.listdir(b)} == was   # 拒绝时输出目录不变,含 compose_plan.json


def test_gpu_memory_is_checked_before_anything_is_built(env, monkeypatch):
    root, built = env
    from molink.runtime import memory
    monkeypatch.setattr(memory, "device_memory", lambda device=0: {"total_mb": 100.0, "free_mb": 50.0, "process_mb": None})
    spec = lambda how: _spec([_model(root, f"g{how}", "edges")],  # noqa: E731
                             execution={"gpu_memory": {"expected_mb": 30, "replicas": 2, "on_shortage": how}})
    with pytest.raises(MemoryError, match="50 MB free of 100, needed 60"):
        compose.build(spec("refuse"), _system())
    assert not built
    said = []
    _f, plan = compose.build(spec("warn"), _system(), log=said.append)
    assert plan["gpu_memory"]["ok"] is False and said[0].startswith("WARNING") and built


def test_quantities_pick_the_exports_that_have_them(env):
    root, _ = env
    q = {"quantities": ["virial", "atom_energies"]}
    ex = {"report_virial": True, "report_atom_energies": True, "concurrency": False}
    dirs = [_model(root, "a", "edges"), _model(root, "a", "shared_vec", **q)]
    _f, plan = compose.build(_spec(dirs, dirs, execution=ex), _system())
    (g,) = plan["model_groups"]
    assert g["sharing"] == "vectors" and "exported without m0 (a_edges) atom_energies" in g["unavailable"]["none"]
    assert g["module_graph"]["report_virial"] and g["module_graph"]["report_atom_energies"]
    with pytest.raises(ValueError, match="exported without"):
        compose.build(_spec([dirs[0]], execution=ex), _system())


def test_molink_run_writes_the_virial_rows(tmp_path, monkeypatch):
    """report 时写 virial.csv;中断续跑与连续跑相同(恢复点之后的行先裁掉);没有模块给维里时没有这个文件。"""
    import numpy as np
    from molink.cli import main
    from molink.forces import quantities
    ip = tmp_path / "spec.json"
    ip.write_text(json.dumps({**_demo_spec(), "schedule": {"report": 20, "save": 40}}))
    argv = ["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(ip),
            "--driver", "molink.runtime.demo:build_force_provider_md"]
    assert main(argv + ["--total-steps", "40", "--out", str(tmp_path / "none")]) == 0
    assert not (tmp_path / "none" / "virial.csv").exists()
    monkeypatch.setattr(quantities, "virial", lambda c: np.arange(9.0).reshape(3, 3) + c.getStepCount())
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(argv + ["--total-steps", "120", "--out", str(a)]) == 0
    assert main(argv + ["--total-steps", "80", "--out", str(b)]) == 0
    with open(b / "virial.csv", "a") as fh:   # 上次在存恢复点之前中断
        fh.write("100," + ",".join(["0"] * 9) + "\n")
    assert main(argv + ["--total-steps", "120", "--out", str(b)]) == 0
    rows = (a / "virial.csv").read_text()
    assert rows == (b / "virial.csv").read_text() and [r.split(",")[0] for r in rows.splitlines()[1:]] == ["20", "40", "60", "80", "100", "120"]
    assert rows.splitlines()[0].split(",")[1:3] == ["dE_dh_ax_kJmol_nm", "dE_dh_ay_kJmol_nm"]


def test_committee_sets_the_mean_weights(env):
    root, _ = env
    a, b = [_model(root, k, "shared_vec", model_config={"seed": n}) for n, k in enumerate("ab")]
    sp = _spec([a], [b], execution={"edge_sharing": "vectors", "concurrency": False})
    _f, plan = compose.build({**sp, "committee": {"every": 10}}, _system())
    mods = plan["model_groups"][0]["module_graph"]["modules"]
    assert [m.get("weight") for m in mods] == [None, 0.5, 0.5, None, None, None] and mods[3]["config"]["grad_weights"] == [0.5, 0.5]
    assert plan["model_groups"][0]["statistics"]["terms"] == ["m0", "m1"] and "driven by the mean force" in compose.plan_text(plan)
    sp["components"][0]["weight"] = 0.9
    with pytest.raises(ValueError, match="use drive: weights"):
        compose.build({**sp, "committee": {"every": 10}}, _system())
    sp["components"][1]["observe_only"] = True
    _f, plan = compose.build({**sp, "committee": {"every": 10, "drive": "weights"}}, _system())
    assert plan["model_groups"][0]["reduction"] == {"m0": {"weight": 0.9}, "m1": {"observe_only": True}}
    with pytest.raises(ValueError, match="two or more jax_mlp components"):
        compose.build({**_spec([a]), "committee": {"every": 10}}, _system())
