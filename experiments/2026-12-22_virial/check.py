"""真实 JAX 模型的维里与每原子能量(GPU)。check.py <pair|dpa4|mace>
1 对 CPU 参照(同一函数);2 对盒矢量差分:分数坐标固定、改盒子重建坐标、只用能量(与求导路径独立);3 每原子能量之和 = 能量;
4(pair)三种接法、两个模型、并发一致;能量与力和不要这两个量时逐位相同;5 没导出的模型要这两个量时报错。"""
import json, os, sys
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
import numpy as np, openmm as mm  # noqa: E401,E402
from common import SE, config, energy_forces, spec, system  # noqa: E402
from molink import compose  # noqa: E402
import molinkforce  # noqa: E402
CASE, V = sys.argv[1], "<repo>/experiments/2026-12-22_virial/models"
_s, BOX, POS, _r = config("cubic")
BOX = np.asarray(BOX, float)
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def ctx(dirs, n=1, q=True, box=None, **ex):
    s = system("cubic")
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    if q:
        ex.update(report_virial=True, report_atom_energies=True)
    compose.attach(spec(dirs, n=n, edge_sharing=ex.pop("edge_sharing", "vectors"), concurrency=ex.pop("concurrency", False), **ex), s, log=lambda m: None)
    c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(POS)
    return c


def quant(c):
    e, f = energy_forces(c)
    g = next(molinkforce.MOLINKForce.cast(x) for x in c.getSystem().getForces() if molinkforce.MOLINKForce.isinstance(x))
    ms = [m for m in range(g.getNumModules()) if g.getModuleProducesForces(m)]
    return e, f, sum(np.array(g.getModuleVirial(c, m)) for m in ms).reshape(3, 3), sum(np.array(g.getModuleAtomEnergies(c, m)) for m in ms)


from molink.doctor import device_arch  # noqa: E402
A = f"_sm_{device_arch()}"
d = f"{V}/{CASE}_v{A}"
ref = np.load(f"{d}/cpu_ref_cubic.npz")
c = ctx([d])
e, f, w, ea = quant(c)
fr = np.abs(f - ref["F"]).max() / np.abs(ref["F"]).max()
w0 = ref["virial"].reshape(3, 3)
wr, ar = np.abs(w - w0).max() / np.abs(w0).max(), np.abs(ea - ref["atom_energies"]).max() / np.abs(ea).max()
print(f"E {e:.4f} kJ/mol; virial diagonal {np.round(np.diag(w), 3)} kJ/mol/nm; GPU vs CPU: force {fr:.1e}, virial {wr:.1e}, atom energies {ar:.1e}")
check(wr <= 10 * max(fr, 1e-7), "virial against the CPU reference (within 10 x the force difference)")
check(abs(ea.sum() - e) <= 1e-6 * max(1.0, np.abs(ea - ea.mean()).sum()) + 1e-12 * abs(e), f"sum of atom energies - energy = {ea.sum() - e:.1e}")
sym = BOX.T @ w
check(np.abs(sym - sym.T).max() <= 1e-4 * np.abs(sym).max(), f"h^T dE/dh symmetric: {np.abs(sym - sym.T).max() / np.abs(sym).max():.1e}")
s = POS @ np.linalg.inv(BOX)
TILT = np.array([[0, 0, 0], [1e-6, 0, 0], [1e-6, 1e-6, 0]])   # CUDA 不许长方盒中途变三斜:默认盒就带一点倾斜
ct = ctx([d], box=BOX + TILT)


def E(h):
    h = h + TILT
    ct.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in h])
    ct.setPositions(s @ h)
    return energy_forces(ct)[0]


for eps in (1e-3, 3e-3):
    fd = np.zeros((3, 3))
    for k, l in ((0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1)):   # OpenMM 的盒是下三角
        u = np.zeros((3, 3)); u[k, l] = eps
        fd[k, l] = (8 * (E(BOX + u) - E(BOX - u)) - E(BOX + 2 * u) + E(BOX - 2 * u)) / (12 * eps)
    m = np.tril(np.ones((3, 3), bool))
    res = np.abs(fd - w)[m].max() / np.abs(w).max()
    print(f"  five-point differences of the energy, step {eps} nm: largest deviation {res:.1e} of max|dE/dh|")
    if eps == 3e-3:
        check(res <= 4e-2, "virial against finite differences (4e-2, the force threshold of force_provider_gpu_v4)")
del ct
if CASE == "pair":
    dirs = [f"{V}/pair_{k}{A}" for k in "xyv"]
    one = quant(ctx(dirs, edge_sharing="none"))
    for sh, conc in (("edges", False), ("vectors", False), ("vectors", True)):
        q = quant(ctx(dirs, n=2, edge_sharing=sh, concurrency=conc))
        r = [np.abs(np.asarray(a) - 2 * np.asarray(b)).max() / np.abs(2 * np.asarray(b)).max() for a, b in zip(q, one)]
        check(max(r) <= 2e-6, f"two models, {sh}{' concurrent' if conc else ''} = 2 x one: energy {r[0]:.0e} force {r[1]:.0e} virial {r[2]:.0e} atoms {r[3]:.0e}")
    M75 = device_arch() == 75   # 12-16 不带量的导出:180 用 v_shared / x_compact,5090 用 fulda/models
    OLDV, OLDX = (f"{SE}/v_shared", f"{SE}/x_compact") if M75 else (f"{SE}/fulda/models/pair_v", f"{SE}/fulda/models/pair_x")
    p = energy_forces(ctx(dirs, edge_sharing="vectors", q=False))
    # 能量最后一位在重复建的 Context 之间本来就会跳(边的求和次序;experiments/2026-12-22_regression/diag.py),力逐位相同
    check(abs(p[0] - e) <= 1e-14 * abs(e) and np.array_equal(p[1], f), f"forces bitwise the same when the quantities are not asked for, energy to {abs(p[0] - e):.1e} kJ/mol")
    o = energy_forces(ctx([OLDV], q=False))
    check(abs(o[0] - e) <= 1e-12 * abs(e) and np.abs(o[1] - f).max() <= 1e-6 * np.abs(f).max(), f"same as the export without --quantities: force {np.abs(o[1] - f).max() / np.abs(f).max():.0e}")
    from molink.forces.entries import module_graph
    from molink.compose import graph
    g = graph.build([{"id": "a", "variants": {"edges": {"dir": OLDX, "meta": json.load(open(f"{OLDX}/meta.json"))}}}], "none", False,
                    {"jax": os.environ["MOLINK_JAX_MLP_LIB"], "pjrt": os.environ["MOLINK_PJRT_PLUGIN"]}, {"report_virial": True})
    try:
        s2 = system("cubic")
        for x in module_graph.build(g, s2):
            s2.addForce(x)
        mm.Context(s2, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"))
        check(False, "old export accepted")
    except Exception as x:  # noqa: BLE001
        check("exported without it" in str(x), f"old export refused: {str(x)[-110:]}")
print(CASE, "ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(bool(fails))
