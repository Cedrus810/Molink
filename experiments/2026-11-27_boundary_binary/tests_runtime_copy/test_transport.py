"""esc.v2 消息 schema 与表帧(移植自 openmm-ES tests/protocol/test_protocol.py 的 test_schema / test_table_frames,
2026-11-18 快照;导入 om_sampling.transport → molink.runtime.transport,其余逐字不动)。

Exact checks: JSON round trip、畸形消息拒绝、NaN 拒绝;1-D float64 表走原始帧、逐位还原(含 -0.0 / 次正规数)、
标量与其他消息保持纯 JSON、旧版单帧 JSON 仍可解码、3 种坏帧拒绝。
"""

import json

import numpy as np
import pytest

from molink.runtime.transport import protocol as P


def test_schema():
    m = P.make(P.CV_SAMPLE, "r", 0, 123, 1, 10, sim_time_ps=0.02, bias_version_used=0, cv=[1.0], cv_units=["nm"],
               initial=False, update=True)
    assert P.decode(P.encode(m)) == m
    bad = [dict(m, protocol="esc.v0"), dict(m, seq=None), {k: v for k, v in m.items() if k != "update"},
           P.make(P.PING, "r", 0, 1, sent_seq=0) | {"seq": 3}, dict(m, message="NOPE")]
    for b in bad:
        with pytest.raises(P.ProtocolError):
            P.validate(b)
    with pytest.raises(P.ProtocolError):
        P.decode(b"not json")
    with pytest.raises(ValueError):  # NaN is not JSON
        P.encode(dict(m, cv=[float("nan")]))
    print("  schema: round trip ok, 6 malformed messages rejected, NaN refused")


def test_table_frames():
    """2026-11-05 (protocol.md §1 Framing): 1-D float tables in RESULT.parameters / READY.target ride in raw float64
    frames; decode gives back the identical Python lists; scalars and other messages stay plain JSON."""
    rng = np.random.default_rng(5)
    tab = (rng.standard_normal(1001) * 1e3).tolist() + [5e-324, -0.0, 1.7976931348623157e308]
    m = P.make(P.RESULT, "r", 0, 1, step=500, sample_seq=2, update_id=3, incarnation=1, summary={"hills": 4},
               parameters={"mtd": tab, "k_phi": 2.5, "other": list(reversed(tab))})
    f = P.encode(m)
    assert len(f) == 3 and len(f[1]) == 8 * len(tab), [len(x) for x in f]
    back = P.decode(f)
    # 2026-11-27 C1: tables come back as read-only float64 ndarrays (no .tolist()), bitwise the same values
    mtd = back["parameters"]["mtd"]
    assert isinstance(mtd, np.ndarray) and mtd.dtype == np.float64 and not mtd.flags.writeable
    assert [x.hex() for x in mtd.tolist()] == [x.hex() for x in tab]  # bitwise, incl. -0.0 / denormal
    assert P.same_value(back, m) and {k: v for k, v in back.items() if k != "parameters"} == \
        {k: v for k, v in m.items() if k != "parameters"} and back["parameters"]["k_phi"] == 2.5
    r = P.make(P.READY, "r", 0, 1, resume_step=None, last_seq=0, update_id=0, target={"mtd": tab}, target_step=0,
               incarnation=1)
    assert len(P.encode(r)) == 2 and P.same_value(P.decode(P.encode(r)), r)
    r0 = dict(r, target=None)
    assert len(P.encode(r0)) == 1 and P.decode(P.encode(r0)) == r0
    s = P.make(P.CV_SAMPLE, "r", 0, 1, 1, 10, sim_time_ps=0.02, bias_version_used=0, cv=[1.0, 2.0], cv_units=["nm"] * 2,
               initial=False, update=True)
    assert len(P.encode(s)) == 1  # only RESULT / READY tables are framed
    assert P.decode(json.dumps(m).encode()) == m  # plain single-frame JSON (pending buffers of older runs) still decodes
    with pytest.raises(ValueError):
        P.encode(dict(m, parameters={"mtd": [1.0, float("inf")]}))
    for broken in ([f[0], f[1]], [f[0], f[1], f[2], f[2]], [f[0], f[1][:-3], f[2]]):
        with pytest.raises(P.ProtocolError):
            P.decode(broken)
    print("  table frames: bitwise round trip, scalars stay JSON, single frame still decodes, 3 broken framings refused")
