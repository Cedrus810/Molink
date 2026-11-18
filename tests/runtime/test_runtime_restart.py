"""SegmentRunner 续跑与版本化参数(移植自 openmm-ES tests/restart/test_restart.py,2026-11-18 快照;ala2 +
TorchForce 的力侧夹具换成 tests.helpers 的小型确定性 Reference 夹具,判据逐字保留):

Run A: straight 0 -> 400 steps. Run B: the same, but crashes at step 250 after its last checkpoint (150), leaving
colvar rows and bias versions beyond the checkpoint; then a fresh System/Context/runner resumes from the outdir.
Checks (exact, no tolerance: same platform, same API call sequence, deterministic forces):
  * final positions and velocities of B are bitwise equal to A;
  * colvar.dat and bias_versions.jsonl of B are identical to A (stale rows were truncated);
  * versioning: the schedule moves the restraint centre every segment, so version v is committed at boundary
    (v - 1) * n and the colvar row at step b reports version b/n - 1 (the version that governed (b - n, b]); every
    committed parameter set equals the linear interpolation of the schedule at its step.
"""

import json
import os
import shutil
import tempfile

import numpy as np
import pytest

from helpers import DictIdentity, DistReadout, ParamTarget, RampSchedule, build_context
from molink.runtime.segment import SegmentRunner

N, TOTAL, CRASH = 50, 400, 250
BASE = os.path.join(tempfile.gettempdir(), "molink_rt_tests", "restart")

BIAS = {"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": [200.0],
        "update_schedule": [{"step": 0, "at": [-1.2]}, {"step": TOTAL, "at": [1.0]}]}


class Crash(Exception):
    pass


def _fresh(outdir, crash_at=None):
    cfg = {"cv_names": DistReadout.cv_names, "biases": [BIAS], "sidecar": {}}
    _, ctx = build_context(at0=-1.2)
    kw = dict(run_id="restart-test", checkpoint_every=3, config=cfg, local_schedule=RampSchedule(BIAS))
    if crash_at is None:
        return SegmentRunner(ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, outdir, **kw), ctx

    class R(SegmentRunner):
        def _commit_schedule(self, step):
            if step == crash_at:
                raise Crash(step)
            SegmentRunner._commit_schedule(self, step)
    return R(ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, outdir, **kw), ctx


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def test_restart_and_versions():
    da, db = os.path.join(BASE, "A"), os.path.join(BASE, "B")
    for d in (da, db):
        shutil.rmtree(d, ignore_errors=True)
    ra, ca = _fresh(da)
    ra.run(TOTAL)
    pa, va = _final(ca)
    rb, cb = _fresh(db, crash_at=CRASH)
    with pytest.raises(Crash):
        rb.run(TOTAL)
    stale = sum(1 for l in open(os.path.join(db, "colvar.dat")) if not l.startswith("#") and int(l.split()[0]) > 150)
    print(f"  B crashed at step {CRASH}: last checkpoint step {json.load(open(os.path.join(db, 'state.json')))['step']}, "
          f"{stale} colvar rows beyond it")
    assert stale > 0
    del rb, cb
    cfg = {"cv_names": DistReadout.cv_names, "biases": [BIAS], "sidecar": {}}
    _, cr = build_context()  # fresh System / Context, no positions set: everything comes from the checkpoint
    SegmentRunner(cr, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, db, run_id="ignored",
                  checkpoint_every=3, config=cfg, local_schedule=RampSchedule(BIAS)).run(TOTAL)
    pb, vb = _final(cr)
    dp, dv = np.abs(pa - pb).max(), np.abs(va - vb).max()
    print(f"  A vs resumed B after {TOTAL} steps: max |dpos| {dp:.1e} nm, max |dvel| {dv:.1e} nm/ps")
    for f in ("colvar.dat", "bias_versions.jsonl"):
        same = open(os.path.join(da, f)).read() == open(os.path.join(db, f)).read()
        print(f"  {f}: identical = {same}")
        assert same
    assert dp == 0 and dv == 0
    # versioning
    rows = np.loadtxt(os.path.join(da, "colvar.dat"), comments="#")
    steps, vers = rows[:, 0].astype(int), rows[:, 2].astype(int)
    expect = np.maximum(steps // N - 1, 0)
    assert (vers == expect).all(), list(zip(steps, vers))
    recs = [json.loads(l) for l in open(os.path.join(da, "bias_versions.jsonl"))]
    from molink.runtime.reference_methods import scheduled_values_from
    for r in recs:
        assert r["step"] == r["version"] * N
        for g, v in scheduled_values_from(BIAS, r["step"]).items():
            assert r["parameters"][g] == pytest.approx(v, abs=1e-12)
    print(f"  {len(recs)} versions, committed at steps {[r['step'] for r in recs]}; colvar versions = steps//{N} - 1")


def test_platform_change_policy():
    """Resume policy T10 (review 2026-11-18): a platform/precision change refuses by default and passes with a
    warning under allow_platform_change=True. The recorded identity is edited to a different precision, since the
    Reference fixture has no precision property to switch."""
    d = os.path.join(BASE, "platform")
    shutil.rmtree(d, ignore_errors=True)
    r, _ = _fresh(d)
    r.run(2 * N)
    p = os.path.join(d, "identity.json")
    ident = json.load(open(p))
    ident["platform"]["precision"] = "mixed"
    with open(p, "w") as fh:
        json.dump(ident, fh, indent=1, sort_keys=True)
    cfg = {"cv_names": DistReadout.cv_names, "biases": [BIAS], "sidecar": {}}

    def resume(allow, log=None):
        _, ctx = build_context()
        return SegmentRunner(ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, d, run_id="ignored",
                             checkpoint_every=3, config=cfg, local_schedule=RampSchedule(BIAS),
                             allow_platform_change=allow, log=log)

    with pytest.raises(ValueError, match="platform/precision changed"):
        resume(False).run(4 * N)
    logs = []
    resume(True, logs.append).run(4 * N)
    assert json.load(open(os.path.join(d, "state.json")))["step"] == 4 * N
    assert any("allow_platform_change=True" in l for l in logs), logs
