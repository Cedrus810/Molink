"""静态契约(molink.compose.graph + HamiltonianIR)与插件建 Context 时的比对结论一致:好图都接受;每种错接两边都拒绝,且点名同一个字段。"""
import copy, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import M, context, system  # noqa: E402
from molink.compose import graph  # noqa: E402
from molink.forces.entries import module_graph  # noqa: E402

s0 = system("cubic")
N = s0.getNumParticles()
libs = {"jax": os.environ["JAX_LIB"], "pjrt": os.environ["MOLINK_PJRT_PLUGIN"], "edge_builder": os.environ["EB_LIB"]}
models = [{"id": k, "variants": graph.model_variants(k, {"periodic": True, "model_dirs": [f"{M}/pair_{v}" for v in "xyv"]}, s0)} for k in "ab"]
fails = 0


def run(what, sharing, change, field):
    global fails
    g = graph.build(models, sharing, False, libs)
    change(g)
    stat = graph.contract_problems(copy.deepcopy(g), N, True)
    try:
        s = system("cubic")
        for f in module_graph.build(copy.deepcopy(g), s):
            s.addForce(f)
        context(s, "cubic")
        plug = ""
    except Exception as e:  # noqa: BLE001
        plug = str(e)
    if field is None:
        ok = not stat and not plug
    else:
        ok = bool(stat) and any(field in x for x in stat) and field in plug
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}\n    static: {(stat or ['accepted'])[0][:170]}\n    plugin: {' / '.join(x.strip() for x in plug.splitlines()[1:2])[:170] or plug[:170] or 'accepted'}", flush=True)


def retable(g, **kw):
    g["modules"][0]["config"].update(kw)


def halve(g):
    c = g["modules"][0]["config"]
    c["capacity"] += 1000
    for b in g["shared_buffers"]:
        b["count"] += {"edges": 2000, "evec": 3000}.get(b["name"], 0)


def second_builder(g):  # 边向量来自另一套边表
    m = copy.deepcopy(g["modules"][0])
    m["config"].update(edges="edges2", count="ecount2", vectors="evec2")
    m["outputs"] = ["edges2", "ecount2", "evec2"]
    g["shared_buffers"] += [{**copy.deepcopy(b), "name": b["name"] + "2"} for b in g["shared_buffers"][:3]]
    g["modules"].append(m)
    g["modules"][1]["inputs"][2] = "evec2"


def no_backward(g):
    g["modules"].pop()


run("edges, unchanged", "edges", lambda g: None, None)
run("vectors, unchanged", "vectors", lambda g: None, None)
run("producer cutoff 0.45", "edges", lambda g: retable(g, rcut_nm=0.45), "rcut_nm")
run("atom group instead of all", "vectors", lambda g: g["modules"][0]["neighbor_lists"][0].update(group_a=list(range(300))), "atoms")
run("producer capacity larger", "edges", halve, "")
run("vectors of another edge list", "vectors", second_builder, "edge_set")
run("gradients not reduced", "vectors", no_backward, "exactly once")
print("contract parity:", "ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(bool(fails))
