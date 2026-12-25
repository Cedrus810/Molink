"""直接看原子重排发生在哪一步:从 OpenMM 的 checkpoint 里读内部原子次序(0..N-1 的一个排列)和 stepsSinceReorder。
model = 双模型(同 resume_probe);cluster = 纯 OpenMM,把散开的粒子往一起拉(tile 数会变),不经 MOLINK。"""
import sys
sys.path[:0] = ["<repo>/experiments/2026-12-22_substrate"]
sys.argv = ["x", "none"]
from resume_probe import config, ctx, mm, np, pos, system  # noqa: E402
N = len(pos)


def order(c):
    raw = c.createCheckpoint()
    for off in range(4):
        a = np.frombuffer(raw[off:off + (len(raw) - off) // 4 * 4], np.int32)
        ok = np.flatnonzero((a[:-N + 1] >= 0) & (a[:-N + 1] < N))
        for i in ok:
            w = a[i:i + N]
            if w.max() == N - 1 and w.min() == 0 and len(np.unique(w)) == N:
                return tuple(w)
    raise RuntimeError("no permutation in the checkpoint")


def cluster():
    s = system("cubic")
    f = mm.CustomExternalForce("50*periodicdistance(x,y,z,0.7,0.7,0.7)^2")
    for i in range(N):
        f.addParticle(i)
    s.addForce(f)
    g = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
    g.setRandomNumberSeed(7)
    return mm.Context(s, g, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})


V = lambda c: np.asarray(c.getState(getVelocities=True).getVelocities(asNumpy=True)._value)  # noqa: E731
for name, make in (("model", lambda: ctx(1, 0, 0, 1)), ("cluster (no MOLINK force)", cluster)):
    a = make()
    a.setPositions(pos)
    a.setVelocitiesToTemperature(300, 5)
    a.getIntegrator().step(100)
    b = make()
    b.loadCheckpoint(a.createCheckpoint())
    oa, ob, ev, first = order(a), order(b), [], None
    print(f"{name}: same internal order right after loading: {oa == ob}")
    for k in range(1, 161):
        a.getIntegrator().step(1), b.getIntegrator().step(1)
        na, nb = order(a), order(b)
        ev += [f"+{k} {w}" for w, x, y in (("continuous", oa, na), ("resumed", ob, nb)) if x != y]
        oa, ob = na, nb
        if first is None and (V(a) != V(b)).any():
            first = k
    print(f"  reorders: {', '.join(ev) or 'none'}; first velocity difference: {'+' + str(first) if first else 'none in 160 steps'}", flush=True)
