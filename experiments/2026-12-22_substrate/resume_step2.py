"""双模型(同 resume_probe.py)的第一处分叉。再加:换一个 checkpoint 时刻;以及"没有 checkpoint,只在同一个 Context 里强制重算"的对照。
随机力量级:每步 dv ~ sqrt(kT/m · (1 − e^{−2γdt}))。"""
import sys
sys.path[:0] = ["<repo>/experiments/2026-12-22_substrate"]
sys.argv = ["x", "none"]
from resume_probe import compose, config, ctx, mm, np, pos  # noqa: E402
m = np.array([{"H": 1.008, "O": 15.999}[x] for x in config("cubic")[0]])
noise = np.sqrt(2.494 / m * (1 - np.exp(-2 * 0.0005)))


def xv(c):
    st = c.getState(getPositions=True, getVelocities=True)
    return np.asarray(st.getPositions(asNumpy=True)._value), np.asarray(st.getVelocities(asNumpy=True)._value)


def follow(what, a, b, steps=170):
    for k in range(1, steps + 1):
        a.getIntegrator().step(1), b.getIntegrator().step(1)
        (xa, va), (xb, vb) = xv(a), xv(b)
        if (va != vb).any():
            dv = np.sqrt((((va - vb) / noise[:, None]) ** 2).mean())
            big = np.abs((va - vb) / noise[:, None]).max(1) > 0.01
            print(f"{what}: first difference at step +{k} (absolute {a.getStepCount()}/{b.getStepCount()}): {int(big.sum())}/306 atoms, "
                  f"rms dv = {dv:.2f} x noise per step (independent noise would give 1.41)", flush=True)
            return
    print(f"{what}: identical for {steps} steps", flush=True)


def fresh(v):
    c = ctx(*v)
    c.setPositions(pos)
    c.setVelocitiesToTemperature(300, 5)
    return c


V, P = (1, 0, 0, 1), (0, 0, 0, 1)
follow("two fresh contexts, no checkpoint, model", fresh(V), fresh(V))
for v, nm in ((V, "model"), (P, "plain LJ, no MOLINK")):
    for at in (100, 30):
        a = fresh(v)
        a.getIntegrator().step(at)
        b = ctx(*v)
        b.loadCheckpoint(a.createCheckpoint())
        follow(f"{nm}, checkpoint at {at}", a, b)
