"""多副本联合恢复点(2026-12-22,F3,验收 E3)。副本交换玩具作业:4 个副本、谐振链、Reference 平台、NumPy 随机数。"""
import json
import os

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
from molink.runtime import ensemble as E  # noqa: E402
from molink.runtime.resume_files import ResumeFileError  # noqa: E402

R, N, SEG = 4, 6, 20
IDENT = {"temperatures": [300.0, 330.0, 363.0, 400.0], "segment": SEG, "schedule": {"exchange": SEG, "save": 100}}
KB = 0.00831446261815324


def _contexts():
    out = []
    for r in range(R):
        s = mm.System()
        f = mm.HarmonicBondForce()
        for i in range(N):
            s.addParticle(12.0)
            if i:
                f.addBond(i - 1, i, 0.25, 1000.0)
        s.addForce(f)
        g = mm.LangevinMiddleIntegrator(IDENT["temperatures"][r], 1.0, 0.002)
        g.setRandomNumberSeed(100 + r)
        c = mm.Context(s, g, mm.Platform.getPlatformByName("Reference"))
        c.setPositions([mm.Vec3(0.25 * i, 0.03 * (i % 2), 0) for i in range(N)])
        c.setVelocitiesToTemperature(300.0, 7 + r)
        out.append(c)
    return out


def _run(outdir, total, inject=None):
    """每 SEG 步交换一次(交换温度),每 100 步存一次。inject(ck, step):存之前调用,可以抛错。返回末态。"""
    ck = E.EnsembleCheckpoint(str(outdir), R, IDENT)
    ctx, st = _contexts(), ck.load()
    rng, step, perm = np.random.default_rng(3), 0, list(range(R))   # perm[副本] = 温度号
    if st:
        st.restore(ctx)
        step, perm = st.step, st.global_state["replica_to_state"]
        rng.bit_generator.state = st.global_state["rng"]
    T = IDENT["temperatures"]
    for r in range(R):
        ctx[r].getIntegrator().setTemperature(T[perm[r]])
    while step < total:
        for c in ctx:
            c.getIntegrator().step(SEG)
        step += SEG
        e = [c.getState(getEnergy=True).getPotentialEnergy()._value for c in ctx]
        for a in range((step // SEG) % 2, R - 1, 2):
            i, j = perm.index(a), perm.index(a + 1)
            d = (1 / (KB * T[a]) - 1 / (KB * T[a + 1])) * (e[i] - e[j])
            if rng.random() < np.exp(min(0.0, d)):
                perm[i], perm[j] = perm[j], perm[i]
                for r in (i, j):
                    ctx[r].getIntegrator().setTemperature(T[perm[r]])
        if step % 100 == 0:
            if inject:
                inject(ck, step)
            ck.save(step, ctx, {"replica_to_state": perm, "rng": rng.bit_generator.state}, states=[{"last_energy": x} for x in e])
    return [np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value) for c in ctx], perm


def _state(d):
    return json.load(open(os.path.join(d, E.STATE)))


def test_failure_in_one_replica_keeps_the_previous_point_and_resumes_exactly(tmp_path, monkeypatch):
    ref, perm = _run(tmp_path / "ref", 400)
    d = tmp_path / "job"
    real = E.write_atomic

    def fail_at_200(ck, step):
        def bad(path, data):
            if "replica_3" in path and "checkpoint_200" in path:
                with open(path + ".tmp", "wb") as fh:  # 写了一半
                    fh.write(data[:10])
                raise OSError("disk full")
            return real(path, data)
        monkeypatch.setattr(E, "write_atomic", bad)
    with pytest.raises(OSError, match="disk full"):
        _run(d, 400, lambda ck, step: step == 200 and fail_at_200(ck, step))
    monkeypatch.setattr(E, "write_atomic", real)
    assert _state(d)["step"] == 100
    got, p2 = _run(d, 400)
    assert p2 == perm and all(np.array_equal(a, b) for a, b in zip(ref, got))  # 与没中断的运行逐位相同
    assert _state(d)["step"] == 400
    for r in range(R):  # 没提交的、更早的都清掉
        names = sorted(os.listdir(d / f"replica_{r}"))
        assert len(names) == 2 and names[0].startswith("checkpoint_400_") and names[1].startswith("ready_400_")


@pytest.mark.parametrize("damage", ["missing", "truncated", "swapped"])
def test_damaged_replica_refuses_and_changes_nothing(tmp_path, damage):
    _run(tmp_path, 100)
    s = _state(tmp_path)
    p = [tmp_path / f"replica_{r}" / s["replicas"][r]["files"]["checkpoint"]["name"] for r in range(R)]
    if damage == "missing":
        p[2].unlink()
    elif damage == "truncated":
        p[2].write_bytes(p[2].read_bytes()[:-8])
    else:
        p[2].write_bytes(p[1].read_bytes())
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    with pytest.raises(ResumeFileError, match="replica 2 checkpoint"):
        _run(tmp_path, 200)
    assert before == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}


def test_identity_is_compared_field_by_field(tmp_path):
    _run(tmp_path, 100)
    other = {**IDENT, "schedule": {"exchange": 10, "save": 100}}
    with pytest.raises(ResumeFileError, match=r"schedule.exchange: 20 -> 10"):
        E.EnsembleCheckpoint(str(tmp_path), R, other).load()
    with pytest.raises(ResumeFileError, match="4 replicas, this run 3"):
        E.EnsembleCheckpoint(str(tmp_path), 3, IDENT).load()


def test_two_processes_style_sessions(tmp_path):
    """协调者与副本各有自己的对象;上一次运行留下的 ready 记录(同一步)不会被这次的发布用到。"""
    old = E.EnsembleCheckpoint(str(tmp_path), 2, {"a": 1})
    old.prepare(0, 50, {"table": b"old"})
    co = E.EnsembleCheckpoint(str(tmp_path), 2, {"a": 1})
    w = [E.EnsembleCheckpoint(str(tmp_path), 2, session=co.session) for _ in range(2)]
    w[1].prepare(1, 50, {"table": b"new1"}, {"k": 1})
    with pytest.raises(E.NotReady) as e:
        co.publish(50)
    assert e.value.missing == [0] and co.load() is None
    w[0].prepare(0, 50, {"table": b"new0"})
    co.publish(50, {"round": 5})
    st = E.EnsembleCheckpoint(str(tmp_path), 2, {"a": 1}).load()
    assert (st.step, st.global_state) == (50, {"round": 5}) and [r["files"]["table"] for r in st.replicas] == [b"new0", b"new1"]
    assert not list((tmp_path / "replica_0").glob(f"*{old.session}*"))
    w[0].prepare(0, 100, {"table": b"x"})
    w[1].prepare(1, 100, {"other": b"y"})
    with pytest.raises(ResumeFileError, match="different kinds"):
        co.publish(100)
    assert co.load().step == 50
    with pytest.raises(ValueError, match="alphanumeric"):
        co.prepare(0, 100, {"../x": b""})
