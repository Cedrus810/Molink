"""委员会每步耗时(306 原子水,Verlet 0.5 fs,mixed,共享边向量)。speed.py <dpa4|mace|both|both_conc>;both* 带权重 1/2 与统计,另测 observe()。"""
import sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_reduction")
from common import *  # noqa: F401,F403
from molink import compose
from molink.forces import hamiltonian
V = f"{R}/experiments/2026-12-22_virial/models"; D = {"dpa4": f"{V}/dpa4_v_{ARCH}", "mace": f"{V}/mace_{'' if ARCH == 'sm_75' else 'cueq_'}v_{ARCH}"}
k = sys.argv[1]; use = list(D) if k.startswith("both") else [k]
s = water("cubic")
sp = {"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": k == "both_conc"}, "components": [{"id": m, "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": [D[m]], "force_group": 1}} for m in use]}
if len(use) > 1:
    sp["committee"] = {"every": 100}
compose.attach(sp, s, log=lambda m: None)
c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPositions(config("cubic")[2]); it = c.getIntegrator(); it.step(200); energy_forces(c)
def t(fn, n):  # noqa: E302
    r = []
    for _ in range(5):
        a = time.perf_counter(); fn(n); energy_forces(c); r.append((time.perf_counter() - a) / n * 1e3)
    return f"{np.median(r):.3f} ({min(r):.3f}-{max(r):.3f}) ms"
print(k, "per step", t(it.step, 300), "| one observe()", t(lambda n: [hamiltonian.observe(c) for _ in range(n)], 50) if len(use) > 1 else "-", flush=True)
