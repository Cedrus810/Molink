"""复核指出的三个问题在真实插件上重查(CUDA 与 Reference)。"""
import csv, sys, tempfile
sys.path.insert(0, "<repo>/experiments/2026-12-22_reduction")
from common import *  # noqa: F401,F403
from molink.forces import committee, hamiltonian
fails = 0
def check(ok, what):  # noqa: E302
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)
LAM = {"parameter": "lam", "default": 0.25}
for plat in ("CUDA", "Reference"):
    big = probe("f64", 1.0, weight=0.0); big["config"]["eps"] = 1e308
    c, f = make({"modules": [probe("f64", 5.0), probe("f64", 3.0, observe_only=True), big, probe("f64", 4.0)],
                 "statistics": [{"name": "s", "terms": [[0], [1]]}, {"name": "t", "terms": [[0], [3]]}]}, box200, X, plat)
    energy_forces(c); E = np.array(f.getModuleEnergies(c))   # 平时的力评估:模块 1 没有执行
    U = hamiltonian.energy_matrix(E, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]])
    check(np.isnan(E[1]) and U[0] == E[0] and np.isnan(U[1]) and not np.isfinite(U[2]) and U[3] == 2 * E[3], f"{plat}: energies {E} -> energy matrix {U}")
    with tempfile.TemporaryDirectory(dir="out") as d:
        w = committee.Watcher(c, d, {"metric": "max", "above": 0.0}); w.start(0); w.observe(1)
        o = hamiltonian.observe(c)[0]["statistics"]; z, = committee.load_selected(d)
        g = f.getForceGroup()
        check(all(np.array_equal(z[f"group{g}/{n}/deviation"], o[n]["deviation"]) for n in "st") and o["s"]["max"] != o["t"]["max"]
              and [r["statistics"] for r in csv.DictReader(open(f"{d}/deviation.csv"))] == ["s", "t"], f"{plat}: both statistics saved, max {o['s']['max']:.3f} / {o['t']['max']:.3f}")
    c, f = make({"modules": [probe("f64", 5.0, weight=LAM, globals={"lam": 0.25})]}, box200, X, plat)
    try:
        v = hamiltonian.parameter_derivative(f, f.getModuleEnergies(c), "lam"); check(False, f"{plat}: returned {v}")
    except ValueError as e:
        check("module 0 itself" in str(e), f"{plat}: {e}")
print("ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
