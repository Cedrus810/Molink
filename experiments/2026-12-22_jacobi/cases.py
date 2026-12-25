"""各构型下 RMSD / 路径 CV 的能量、力与每次求值耗时。cases.py <out.npz>(新旧库各跑一次,compare.py 比较)。"""
import copy, sys, time
import numpy as np
from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import cv_node_bench as nb, force_region as fr
lib = bt.load()
rng = np.random.default_rng(7)
N = nb.N_ATOMS
rot = lambda: (lambda q: q * np.sign(np.linalg.det(q)))(np.linalg.qr(rng.normal(size=(3, 3)))[0])  # noqa: E731
geo = {"random20": rng.normal(size=(20, 3)) * .3, "random200": rng.normal(size=(200, 3)) * .5, "four": rng.normal(size=(4, 3)) * .2,
       "planar": rng.normal(size=(12, 3)) * [.3, .3, 0], "line": np.outer(np.arange(8), [.1, 0, 0]), "cube": np.array([[x, y, z] for x in (0, .3) for y in (0, .3) for z in (0, .3)], float),
       "octahedron": np.array([[.2, 0, 0], [-.2, 0, 0], [0, .2, 0], [0, -.2, 0], [0, 0, .2], [0, 0, -.2]])}
out = {}


def ev(tag, params, refs, x, reps=0):
    s = nb._spec([nb._op("a", **copy.deepcopy(params))], 0)
    r = fr.export(s, refs={"a": refs})
    p = fr.Prepared(lib, r)
    p.set_inputs(x, None)
    p.launch(); lib.call("kc_sync")
    f, e = p.fetch()
    out[tag + "/F"], out[tag + "/E"] = f[:200], e
    if reps:
        v = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(reps):
                p.launch()
            lib.call("kc_sync")
            v.append((time.perf_counter() - t0) / reps * 1e6)
        out[tag + "/us"] = np.median(v)
    p.close()


for name, g in geo.items():
    m = len(g)
    for kind, noise in (("same", 0.0), ("rotated", 0.0), ("noisy", 0.03), ("far", 0.4), ("mirror", 0.0)):
        ref = g + (rng.normal(size=g.shape) * noise)
        ref = ref @ rot() if kind != "same" else ref
        ref = ref * [1, 1, -1] if kind == "mirror" else ref
        x = np.zeros((N, 3)); x[:m] = g + 1.0
        ev(f"rmsd {name} {kind}", dict(kind="rmsd", atoms={"indices": list(range(m))}, ref_file="i", squared=1), {"": ref}, x, 100 if name.startswith("random") and kind == "noisy" else 0)
for m, K in ((20, 5), (200, 24)):
    g = rng.normal(size=(m, 3)) * .3
    fr_ = np.array([(g + 0.02 * k * np.sin(np.arange(3 * m)).reshape(m, 3) + rng.normal(size=g.shape) * .01) @ rot() for k in range(K)])
    x = np.zeros((N, 3)); x[:m] = g + 1.0
    for kd in ("path_s", "path_z"):
        ev(f"{kd} {m}x{K}", dict(kind=kd, atoms={"indices": list(range(m))}, frames_file="i", **{"lambda": 50.0}), {"": fr_}, x, 10)
np.savez(sys.argv[1], **out)
