"""超限的例子是不是退化构型:K 的最大两个特征值的相对间隙(0 = 最优转动不唯一,RMSD 在这里不可导);以及同一个库对坐标 1e-13 nm 扰动的力变化。"""
import copy
import numpy as np
src = open("cases.py").read()
ns = {"__name__": "gap"}
exec(compile(src.split("\nfor name, g in geo.items():")[0].replace("sys.argv[1]", "None"), "cases", "exec"), ns)
rng, rot, geo, N, nb, fr, lib = (ns[k] for k in ("rng", "rot", "geo", "N", "nb", "fr", "lib"))
a, b = np.load("out/old.npz"), np.load("out/new.npz")
pr = np.random.default_rng(1)


def force(m, ref, x):
    s = nb._spec([nb._op("a", kind="rmsd", atoms={"indices": list(range(m))}, ref_file="i", squared=1)], 0)
    p = fr.Prepared(lib, fr.export(s, refs={"a": {"": ref}}))
    p.set_inputs(x, None); p.launch(); lib.call("kc_sync"); f = p.fetch()[0][:200]; p.close()
    return f


rows = []
for name, g in geo.items():
    m = len(g)
    for kind, noise in (("same", 0.0), ("rotated", 0.0), ("noisy", 0.03), ("far", 0.4), ("mirror", 0.0)):
        ref = g + rng.normal(size=g.shape) * noise
        ref = ref @ rot() if kind != "same" else ref
        ref = ref * [1, 1, -1] if kind == "mirror" else ref
        S = (g - g.mean(0)).T @ (ref - ref.mean(0))
        K = np.array([[S[0, 0] + S[1, 1] + S[2, 2], S[1, 2] - S[2, 1], S[2, 0] - S[0, 2], S[0, 1] - S[1, 0]], [0, S[0, 0] - S[1, 1] - S[2, 2], S[0, 1] + S[1, 0], S[2, 0] + S[0, 2]],
                      [0, 0, -S[0, 0] + S[1, 1] - S[2, 2], S[1, 2] + S[2, 1]], [0, 0, 0, -S[0, 0] - S[1, 1] + S[2, 2]]])
        w = np.linalg.eigvalsh(K + np.triu(K, 1).T)
        t = f"rmsd {name} {kind}"
        F = a[t + "/F"]
        x = np.zeros((N, 3)); x[:m] = g + 1.0
        y = x.copy(); y[:m] += pr.normal(size=g.shape) * 1e-13
        sens = np.abs(force(m, ref, x) - force(m, ref, y)).max() / max(np.abs(F).max(), 1.0)
        rows.append(((w[3] - w[2]) / abs(w).max(), np.abs(F - b[t + "/F"]).max() / max(np.abs(F).max(), 1.0), sens, t))
print("相对间隙   新旧力差  同库扰动1e-13的力差")
for r in sorted(rows):
    print(f"{r[0]:.1e}  {r[1]:.1e}  {r[2]:.1e}  {r[3]}")
