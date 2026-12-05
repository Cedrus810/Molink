"""2026-11-27 段边界二进制（openmm-ES docs/design_boundary_binary.md C1 / C2；molink experiments/2026-11-27_boundary_binary）.

C1: tables may be 1-D float64 ndarrays; protocol frames them anywhere in RESULT.parameters / READY.target (dict
    trees) and in the Sidecar state's lanes.method.last_target (HELLO / READY / CHECKPOINT_DONE); decode hands back
    read-only ndarrays; same_value compares them; worker._snapshot keeps them as arrays.
C2: the MD checkpoint keeps tables out of state.json: tables_<step>.npz is written after the .chk and before
    state.json, pruned with them, and put back on resume; state.json without tables_file (before 2026-11-27) reads
    as before.
No GPU, no Sidecar process (the end-to-end path is test_runtime_multiwalker with MOLINK_TEST_ROUND_METHOD=round_probe_np
and the joint G2 acceptance)."""
import json
import os
import types

import numpy as np
import pytest

from molink.runtime import worker as W
from molink.runtime.segment import SegmentRunner, tables_file
from molink.runtime.sidecar_runner import SidecarRunner, _load_checkpoint_arrays, read_checkpoint_state
from molink.runtime.transport import protocol as P


def _tab(n=2001, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n) * 1e3
    a[:3] = [5e-324, -0.0, 1.7976931348623157e308]
    return a


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def _state(target):
    return {"schema": 2, "step": 40, "lanes": {"method": {"method": {"hills": [{"c": 1.0}]}, "update_id": 3,
                                                           "last_target": target, "target_step": 40},
                                               "analysis": {"n": 1}}}


def test_ndarray_tables_in_result_and_ready():
    a, b = _tab(), _tab(seed=8)
    m = P.make(P.RESULT, "r", 0, 1, step=500, sample_seq=2, update_id=3, incarnation=1, summary=None,
               parameters={"mtd": a, "lst": b.tolist(), "k": 2.5, "walkers": {"0": {"t": a}, "1": {"t": b}}})
    f = P.encode(m)
    assert len(f) == 5  # a, list b, two nested arrays
    back = P.decode(f)
    p = back["parameters"]
    for got, ref in ((p["mtd"], a), (p["lst"], b), (p["walkers"]["0"]["t"], a), (p["walkers"]["1"]["t"], b)):
        assert isinstance(got, np.ndarray) and not got.flags.writeable and np.array_equal(_bits(got), _bits(ref))
    assert p["k"] == 2.5 and P.same_value(back, m)
    assert isinstance(m["parameters"]["mtd"], np.ndarray)  # the message given to encode is not modified
    with pytest.raises(ValueError):
        P.encode(dict(m, parameters={"mtd": np.array([1.0, np.nan])}))
    with pytest.raises(ValueError):
        P.encode(dict(m, parameters={"mtd": np.ones(())}))  # 0-D
    with pytest.raises(ValueError):
        P.encode(dict(m, parameters={"mtd": np.zeros(4, dtype=np.float32)}))


@pytest.mark.parametrize("kind,field", [(P.CHECKPOINT_DONE, "state"), (P.READY, "state"), (P.HELLO, "resume_state")])
def test_state_last_target_frames(kind, field):
    a = _tab()
    st = _state({"mtd": a, "k": 1.0})
    kw = {P.CHECKPOINT_DONE: dict(step=40, ckpt_seq=5, incarnation=1),
          P.READY: dict(resume_step=40, last_seq=5, update_id=3, target={"mtd": a}, target_step=40, incarnation=1),
          P.HELLO: dict(resume_step=40, resume_seq=5, sent_seq=5, cv_names=["x"], segment_steps=10, update_stride=1,
                        mode="strict", method="m", biases=[])}[kind]
    if kind == P.HELLO:
        m = P.make(kind, "r", 0, 1, resume_state=st, **kw)
    else:
        m = P.make(kind, "r", 0, 1, **{field: st}, **kw)
    f = P.encode(m)
    assert b"last_target" in f[0] and len(f) == (3 if kind == P.READY else 2)
    assert json.loads(f[0])[field]["lanes"]["method"]["last_target"]["mtd"] == {P.FRAME_KEY: len(f) - 1}
    assert st["lanes"]["method"]["last_target"]["mtd"] is a  # the live state is not touched
    back = P.decode(f)
    t = back[field]["lanes"]["method"]["last_target"]
    assert np.array_equal(_bits(t["mtd"]), _bits(a)) and t["k"] == 1.0
    assert back[field]["lanes"]["method"]["method"] == st["lanes"]["method"]["method"]
    old = dict(m, **{field: _state({"mtd": a.tolist()})})  # list tables in a state stay JSON, as before
    assert len(P.encode(old)) == (2 if kind == P.READY else 1)


def test_same_value():
    a = _tab(50)
    assert P.same_value({"t": a, "k": 1.0}, {"t": a.tolist(), "k": 1.0})
    assert P.same_value({"t": a.copy()}, {"t": a})
    b = a.copy()
    b[10] = np.nextafter(b[10], np.inf)
    assert not P.same_value({"t": a}, {"t": b}) and not P.same_value({"t": a}, {"t": a[:-1]})
    assert not P.same_value({"t": a}, None) and not P.same_value(None, {"t": a}) and P.same_value(None, None)
    assert not P.same_value({"t": a}, {"t": a, "k": 1.0}) and not P.same_value({"t": a}, {"t": {"x": a}})
    assert P.same_value({"k": [1.0, 2.0]}, {"k": [1.0, 2.0]}) and not P.same_value({"k": [1.0]}, {"k": [2.0]})


def test_snapshot_keeps_arrays():
    a = _tab(100)
    part = {"method": {"hills": [{"c": 1.0}], 3: "x"}, "update_id": 2, "last_target": {"mtd": a, "k": 1.5}}
    snap = W._snapshot(part)
    exp = json.loads(json.dumps({**part, "last_target": {"k": 1.5}}))  # the non-array part: JSON round trip as before
    assert {**snap, "last_target": {"k": snap["last_target"]["k"]}} == exp and "3" in snap["method"]
    got = snap["last_target"]["mtd"]
    assert isinstance(got, np.ndarray) and got is not a and np.array_equal(_bits(got), _bits(a))
    a[0] = 123.0
    assert got[0] != 123.0  # a copy taken at capture time
    with pytest.raises(ValueError):
        W._snapshot({"t": np.array([np.inf, 1.0])})
    assert W._snapshot({"x": [1.0, 2]}) == {"x": [1.0, 2]}


def _runner(outdir, keep=1):
    return types.SimpleNamespace(outdir=outdir, p_state=os.path.join(outdir, "state.json"), keep_checkpoints=keep)


def _md_state(step, md_tab, sc_tab):
    return {"run_id": "r", "step": step, "checkpoint": f"checkpoint_{step}.chk",
            "sidecar": {"mode": "strict", "ckpt_step": step, "ckpt_seq": 4, "state": _state({"mtd": sc_tab}),
                        "pending": [], "tables": {"mtd": md_tab}}}


def test_checkpoint_tables_file(tmp_path):
    d = str(tmp_path)
    r = _runner(d)
    files = []
    for step in (100, 200):
        md, sc = _tab(seed=step), _tab(seed=step + 1)
        st = _md_state(step, md, sc)
        arrays = SidecarRunner._checkpoint_arrays(r, st, step)
        assert set(arrays) == {"a0", "a1"} and st["sidecar"]["tables_file"] == tables_file(step)
        md[0] = 9.0  # later changes of the live tables do not reach the checkpoint (copied now)
        text = json.dumps(st)
        assert "e+" not in text and len(text) < 2000  # the tables are not in the JSON
        SegmentRunner._write_checkpoint(r, step, f"checkpoint_{step}.chk", b"chk", text, arrays)
        files.append(sorted(os.listdir(d)))
    assert files[-1] == ["checkpoint_200.chk", "state.json", "tables_200.npz"]  # 100 pruned with its .npz
    st = json.load(open(os.path.join(d, "state.json")))
    _load_checkpoint_arrays(d, st["sidecar"])
    ref_md, ref_sc = _tab(seed=200), _tab(seed=201)
    assert np.array_equal(_bits(st["sidecar"]["tables"]["mtd"]), _bits(ref_md))
    assert np.array_equal(_bits(st["sidecar"]["state"]["lanes"]["method"]["last_target"]["mtd"]), _bits(ref_sc))


def test_checkpoint_keep_and_old_format(tmp_path):
    d = str(tmp_path)
    r = _runner(d, keep=2)
    for step in (100, 200, 300):
        st = _md_state(step, _tab(seed=step), _tab(seed=step + 1))
        arrays = SidecarRunner._checkpoint_arrays(r, st, step)
        SegmentRunner._write_checkpoint(r, step, f"checkpoint_{step}.chk", b"chk", json.dumps(st), arrays)
    assert sorted(os.listdir(d)) == ["checkpoint_200.chk", "checkpoint_300.chk", "state.json", "state_200.json",
                                     "state_300.json", "tables_200.npz", "tables_300.npz"]
    old = json.load(open(os.path.join(d, "state_200.json")))
    _load_checkpoint_arrays(d, old["sidecar"])
    assert np.array_equal(_bits(old["sidecar"]["tables"]["mtd"]), _bits(_tab(seed=200)))
    # list tables (state.json before 2026-11-27, or callers before C1): stay in the JSON, no .npz
    st = _md_state(400, _tab(seed=400).tolist(), _tab(seed=401).tolist())
    assert SidecarRunner._checkpoint_arrays(r, st, 400) == {} and "tables_file" not in st["sidecar"]
    before = json.dumps(st)
    _load_checkpoint_arrays(d, st["sidecar"])
    assert json.dumps(st) == before


def _opes_kernels(n, seed=3):
    """B2 (openmm-ES docs/design_opes_gpu_table.md): {bias: {"kernels": n x (1 + 2d), "zed", "kdenorm"}}, d = 2."""
    k = np.random.default_rng(seed).standard_normal((n, 5))
    if n:
        k[0, 0] = -0.0
    return {"kernels": k, "zed": 1.2345678901234567, "kdenorm": 2.5e-3}


@pytest.mark.parametrize("n", [11609, 1, 0])
def test_opes_kernel_dict_frames_and_npz(n, tmp_path):
    kd = _opes_kernels(n)
    m = P.make(P.RESULT, "r", 0, 1, step=500, sample_seq=2, update_id=3, incarnation=1, summary={"kernels": n},
               parameters={"os": kd, "op": _tab(100)})
    f = P.encode(m)
    hdr = json.loads(f[0])["parameters"]["os"]["kernels"]
    assert hdr == {P.FRAME_KEY: 1, P.SHAPE_KEY: [n, 5]} and len(f[1]) == 8 * n * 5
    back = P.decode(f)["parameters"]
    assert back["os"]["kernels"].shape == (n, 5) and np.array_equal(_bits(back["os"]["kernels"]), _bits(kd["kernels"]))
    assert back["os"]["zed"] == kd["zed"] and back["os"]["kdenorm"] == kd["kdenorm"] and P.same_value(back, m["parameters"])
    bad = [f[0].replace(b'"shape": [' + str(n).encode(), b'"shape": [' + str(n + 1).encode())] + f[1:]
    with pytest.raises(P.ProtocolError):
        P.decode(bad)
    # in the Sidecar state (CHECKPOINT_DONE) and in the MD checkpoint (npz keeps the shape)
    st = _state({"os": kd})
    done = P.decode(P.encode(P.make(P.CHECKPOINT_DONE, "r", 0, 1, step=40, ckpt_seq=5, incarnation=1, state=st)))
    got = done["state"]["lanes"]["method"]["last_target"]["os"]["kernels"]
    assert got.shape == (n, 5) and np.array_equal(_bits(got), _bits(kd["kernels"]))
    snap = W._snapshot({"last_target": {"os": kd}})
    assert np.array_equal(_bits(snap["last_target"]["os"]["kernels"]), _bits(kd["kernels"]))
    d = str(tmp_path)
    r = _runner(d)
    mds = _md_state(100, _tab(), _tab())
    mds["sidecar"]["tables"] = {"os": kd}
    mds["sidecar"]["state"] = _state({"os": kd})
    arrays = SidecarRunner._checkpoint_arrays(r, mds, 100)
    SegmentRunner._write_checkpoint(r, 100, "checkpoint_100.chk", b"chk", json.dumps(mds), arrays)
    back = json.load(open(os.path.join(d, "state.json")))
    assert back["sidecar"]["tables"]["os"]["zed"] == kd["zed"]  # scalars stay JSON
    _load_checkpoint_arrays(d, back["sidecar"])
    for t in (back["sidecar"]["tables"]["os"], back["sidecar"]["state"]["lanes"]["method"]["last_target"]["os"]):
        assert t["kernels"].shape == (n, 5) and np.array_equal(_bits(t["kernels"]), _bits(kd["kernels"]))


def _c3_state():
    """C3: the method state itself carries ndarrays, nested (composite: one state per component), next to lists."""
    st = _state({"os": _opes_kernels(7)})
    st["lanes"]["method"]["method"] = {
        "components": {"op": {"kernels": _opes_kernels(11609, seed=5)["kernels"], "counter": 12, "zed": 0.25,
                              "sum_weights": 3.5},
                       "os": {"kernels": _opes_kernels(0)["kernels"], "counter": 0, "zed": 1.0}},
        "hills": [{"c": 1.0}], "log": [1, 2, 3]}
    return st


def _same_tree(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and \
            np.array_equal(_bits(a), _bits(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_tree(a[k], b[k]) for k in a)
    return a == b


@pytest.mark.parametrize("kind,field", [(P.CHECKPOINT_DONE, "state"), (P.READY, "state"), (P.HELLO, "resume_state")])
def test_c3_arrays_anywhere_in_state(kind, field):
    st = _c3_state()
    kw = {P.CHECKPOINT_DONE: dict(step=40, ckpt_seq=5, incarnation=1),
          P.READY: dict(resume_step=40, last_seq=5, update_id=3, target=None, target_step=40, incarnation=1),
          P.HELLO: dict(resume_step=40, resume_seq=5, sent_seq=5, cv_names=["x"], segment_steps=10, update_stride=1,
                        mode="strict", method="m", biases=[])}[kind]
    m = P.make(kind, "r", 0, 1, **{field: st}, **kw)
    f = P.encode(m)
    assert len(f) == 4 and len(f[0]) < 4000  # JSON + the 3 arrays of the state as frames (none left in the JSON)
    back = P.decode(f)
    assert _same_tree(back[field], st)
    assert isinstance(st["lanes"]["method"]["method"]["components"]["op"]["kernels"], np.ndarray)  # live state kept
    snap = W._snapshot(st)
    assert _same_tree(snap, st) and snap["lanes"]["method"]["method"]["components"]["op"]["kernels"] is not \
        st["lanes"]["method"]["method"]["components"]["op"]["kernels"]


def test_c3_checkpoint_whole_state_and_reader(tmp_path):
    d = str(tmp_path)
    r = _runner(d, keep=2)
    st = _c3_state()
    mds = _md_state(100, _tab(), _tab())
    mds["sidecar"]["state"] = st
    arrays = SidecarRunner._checkpoint_arrays(r, mds, 100)
    assert len(arrays) == 4  # sidecar.tables + 3 in the state (last_target os, components op / os)
    text = json.dumps(mds)
    assert len(text) < 5000
    SegmentRunner._write_checkpoint(r, 100, "checkpoint_100.chk", b"chk", text, arrays)
    for name in ("state.json", "state_100.json"):
        back = read_checkpoint_state(os.path.join(d, name))
        assert _same_tree(back["sidecar"]["state"], st)
        assert np.array_equal(_bits(back["sidecar"]["tables"]["mtd"]), _bits(_tab()))
    plain = json.load(open(os.path.join(d, "state.json")))
    ph = plain["sidecar"]["state"]["lanes"]["method"]["method"]["components"]["op"]["kernels"]
    assert set(ph) == {"$npz"} and plain["sidecar"]["tables_file"] == "tables_100.npz"  # plain json.load: placeholders
    old = os.path.join(d, "old_state.json")  # before 2026-11-27: everything in the JSON, returned as it is
    json.dump({"step": 1, "sidecar": {"state": {"lanes": {"method": {"method": {"kernels": [[1.0, 2.0]]}}}}}},
              open(old, "w"))
    assert read_checkpoint_state(old)["sidecar"]["state"]["lanes"]["method"]["method"]["kernels"] == [[1.0, 2.0]]
