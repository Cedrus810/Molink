"""Message schema `esc.v2` (docs/protocol.md). JSON, no tensors or pickles (v0.3 §1.3, §6.1), no hashes; large 1-D
float tables of RESULT / READY ride in raw float64 frames after the JSON frame (2026-11-05, see encode()).

v2 (Phase 3, decision D3): the Sidecar keeps no checkpoint files. CHECKPOINT_DONE carries the Sidecar state, the MD
stores it inside its own checkpoint, and HELLO hands it back on resume. READY carries the current target.
"""
from __future__ import annotations

import json
import time

import numpy as np

PROTOCOL = "esc.v2"

# MD -> Sidecar
HELLO, CV_SAMPLE, COMMITTED, CHECKPOINT, PING, BYE = "HELLO", "CV_SAMPLE", "COMMITTED", "CHECKPOINT", "PING", "BYE"
SEQUENCED = (CV_SAMPLE, COMMITTED, CHECKPOINT)
CONTROL = (HELLO, PING, BYE)
# Sidecar -> MD
READY, ACK, RESULT, CHECKPOINT_DONE, PONG, ERROR = "READY", "ACK", "RESULT", "CHECKPOINT_DONE", "PONG", "ERROR"
TO_MD = (READY, ACK, RESULT, CHECKPOINT_DONE, PONG, ERROR)

ERROR_CODES = ("NEED_HELLO", "OUT_OF_ORDER", "BAD_MESSAGE", "CONFIG_MISMATCH", "STATE_CONFLICT", "INTERNAL",
               "CV_OUTSIDE_GRID")

REQUIRED = {
    HELLO: ("resume_step", "resume_seq", "resume_state", "sent_seq", "cv_names", "segment_steps", "update_stride", "mode",
            "method", "biases"),
    CV_SAMPLE: ("sim_time_ps", "bias_version_used", "cv", "cv_units", "initial", "update"),
    COMMITTED: ("version", "update_id", "produced_at_step"),
    CHECKPOINT: (),
    PING: ("sent_seq",), BYE: (),
    READY: ("resume_step", "last_seq", "update_id", "target", "target_step"),
    ACK: ("ack_seq",),
    RESULT: ("sample_seq", "update_id", "parameters"),
    CHECKPOINT_DONE: ("ckpt_seq", "state"),
    PONG: ("queue", "processing", "active_session", "ping_sent_seq", "received_seq", "last_result_step",
           "last_done_step"),
    ERROR: ("code", "detail", "ref_seq"),
}
ENVELOPE = ("protocol", "message", "run_id", "walker_id", "session", "seq", "step", "sent_at")


# optional fields: HELLO "shape" (several walkers); READY "state" (several walkers); RESULT / READY "summary"


class ProtocolError(ValueError):
    pass


def make(message: str, run_id: str, walker_id: int, session: int | None, seq: int | None = None,
         step: int | None = None, **fields) -> dict:
    m = {"protocol": PROTOCOL, "message": message, "run_id": run_id, "walker_id": int(walker_id), "session": session,
         "seq": seq, "step": step, "sent_at": time.time()}
    m.update(fields)
    validate(m)
    return m


def validate(m: dict) -> dict:
    if not isinstance(m, dict):
        raise ProtocolError(f"message is not an object: {type(m).__name__}")
    missing = [k for k in ENVELOPE if k not in m]
    if missing:
        raise ProtocolError(f"missing envelope fields {missing}")
    if m["protocol"] != PROTOCOL:
        raise ProtocolError(f"protocol {m['protocol']!r} != {PROTOCOL!r}")
    kind = m["message"]
    if kind not in REQUIRED:
        raise ProtocolError(f"unknown message {kind!r}")
    missing = [k for k in REQUIRED[kind] if k not in m]
    if missing:
        raise ProtocolError(f"{kind}: missing fields {missing}")
    if kind in SEQUENCED:
        if not isinstance(m["seq"], int) or m["seq"] < 1:
            raise ProtocolError(f"{kind}: seq must be an int >= 1, got {m['seq']!r}")
        if not isinstance(m["step"], int):
            raise ProtocolError(f"{kind}: step must be an int, got {m['step']!r}")
    elif kind in CONTROL and m["seq"] is not None:
        raise ProtocolError(f"{kind}: control messages carry seq = null")
    if kind in TO_MD and "incarnation" not in m:
        raise ProtocolError(f"{kind}: Sidecar messages carry incarnation")
    if kind == ERROR and m["code"] not in ERROR_CODES:
        raise ProtocolError(f"unknown error code {m['code']!r}")
    return m


# Table frames (2026-11-05, docs/protocol.md §1 "Framing"): the 1-D float tables in RESULT.parameters and READY.target
# travel as raw little-endian float64 frames after the JSON frame; the JSON keeps {"$frame": k} (k >= 1) in their place.
# JSON encode/decode of a 23k-point table cost ~25 + 5 ms per update in a strict run
# (experiments/2026-11-02_perf_sidecar/RESULTS.md).
# 2026-11-27 (openmm-ES docs/design_boundary_binary.md C1 / C2; molink experiments/2026-11-27_boundary_binary):
#   * a table may be a 1-D float64 ndarray (or, as before, a list of floats); decode() hands back ndarrays
#     (np.frombuffer, read-only), no .tolist(). float64 only changes container: the values are bitwise the same.
#   * ndarrays anywhere in the dict tree of those fields travel as frames (per-walker targets nest one level;
#     B2: {bias: {"kernels": n x (1+2d), "zed", "kdenorm"}}); non-1-D arrays carry "shape" next to "$frame";
#     lists are framed only at the top level, as before, so the wire format of list tables is unchanged.
#   * the Sidecar state (HELLO.resume_state, READY.state, CHECKPOINT_DONE.state): ndarrays anywhere in its dict tree
#     travel as frames too (C2: last_target; C3: the method state, e.g. OPES kernels n x (1+2d); not inside lists).
#   * same_value(): == for tables that may be ndarrays (np.array_equal semantics; NaN never enters a table).
TABLE_FIELDS = {RESULT: "parameters", READY: "target"}
STATE_FIELDS = {HELLO: "resume_state", READY: "state", CHECKPOINT_DONE: "state"}
FRAME_KEY = "$frame"
SHAPE_KEY = "shape"
_F64 = np.dtype("<f8")


def _finite(a: np.ndarray) -> np.ndarray:
    if not np.isfinite(a).all():
        raise ValueError("Out of range float values are not JSON compliant")  # = json.dumps(allow_nan=False)
    return a


def _ndarray_frame(a: np.ndarray) -> np.ndarray:
    if a.dtype != np.float64 or a.ndim < 1:
        raise ValueError(f"table arrays must be float64 with ndim >= 1, got {a.dtype} with shape {a.shape}")
    return np.ascontiguousarray(_finite(a), dtype=_F64)


def _put_frame(a: np.ndarray, frames: list) -> dict:
    """Append the frame of float64 array a; the placeholder is {"$frame": k}, plus "shape" when a is not 1-D
    (2026-11-27 B2: OPES kernels n x (1 + 2d))."""
    frames.append(a.tobytes())
    return {FRAME_KEY: len(frames)} if a.ndim == 1 else {FRAME_KEY: len(frames), SHAPE_KEY: list(a.shape)}


def _table_array(v):
    """A table value to frame -> float64 array; else None (stays JSON). Lists: 1-D, >= 2 Python floats (as before)."""
    if isinstance(v, np.ndarray):
        return _ndarray_frame(v)
    if not isinstance(v, list) or len(v) < 2 or not isinstance(v[0], float):
        return None
    a = np.asarray(v)
    if a.dtype != np.float64 or a.ndim != 1:
        return None
    return _finite(a).astype(_F64, copy=False)


def _frame_arrays(d: dict, frames: list) -> dict:
    """Copy of the dict tree d with every ndarray replaced by {"$frame": k} (k = its 1-based frame index)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = _put_frame(_ndarray_frame(v), frames)
        elif isinstance(v, dict):
            out[k] = _frame_arrays(v, frames)
        else:
            out[k] = v
    return out


def encode(m: dict) -> list[bytes]:
    """Frames of one message: [JSON] or [JSON, table 1, table 2, ...]."""
    frames = []
    field = TABLE_FIELDS.get(m.get("message"))
    tables = m.get(field) if field else None
    if isinstance(tables, dict):
        repl = {}
        for k, v in tables.items():
            a = _table_array(v)
            if a is not None:
                repl[k] = _put_frame(a, frames)
            elif isinstance(v, dict):
                repl[k] = _frame_arrays(v, frames)
            else:
                repl[k] = v
        if frames:
            m = dict(m, **{field: repl})
    sfield = STATE_FIELDS.get(m.get("message"))
    st = m.get(sfield) if sfield else None
    if isinstance(st, dict):
        n = len(frames)
        framed = _frame_arrays(st, frames)  # a copy of the dict tree; the live state is not touched
        if len(frames) > n:
            m = dict(m, **{sfield: framed})
    return [json.dumps(m, allow_nan=False).encode()] + frames


def _unframe(d: dict, extra, kind, used: list) -> None:
    """In place: {"$frame": k} -> read-only float64 ndarray over frame k (no copy for bytes frames)."""
    for k, v in d.items():
        if isinstance(v, dict) and FRAME_KEY in v and set(v) <= {FRAME_KEY, SHAPE_KEY}:
            i = v[FRAME_KEY]
            if not isinstance(i, int) or not 1 <= i <= len(extra) or len(extra[i - 1]) % 8:
                raise ProtocolError(f"{kind}: bad table frame {i!r} for {k!r} ({len(extra)} frames)")
            buf = extra[i - 1]
            a = np.frombuffer(buf if isinstance(buf, bytes) else bytes(buf), dtype=_F64)
            shape = v.get(SHAPE_KEY)
            if shape is not None:
                if not (isinstance(shape, list) and shape and all(isinstance(x, int) and x >= 0 for x in shape)
                        and int(np.prod(shape)) == a.size):
                    raise ProtocolError(f"{kind}: bad shape {shape!r} for frame {i} of {k!r} ({a.size} values)")
                a = a.reshape(shape)
            d[k] = a
            used[0] += 1
        elif isinstance(v, dict):
            _unframe(v, extra, kind, used)


def decode(frames) -> dict:
    """Inverse of encode(); also takes a single bytes frame (plain JSON, as before 2026-11-05)."""
    if isinstance(frames, (bytes, bytearray, memoryview)):
        frames = [frames]
    try:
        m = json.loads(bytes(frames[0]).decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"not JSON: {e}") from None
    if not isinstance(m, dict):
        raise ProtocolError(f"message is not an object: {type(m).__name__}")
    extra = frames[1:]
    kind = m.get("message")
    used = [0]
    field = TABLE_FIELDS.get(kind)
    tables = m.get(field) if field else None
    if isinstance(tables, dict):
        _unframe(tables, extra, kind, used)
    sfield = STATE_FIELDS.get(kind)
    st = m.get(sfield) if sfield else None
    if isinstance(st, dict) and extra:
        _unframe(st, extra, kind, used)
    if used[0] != len(extra):
        raise ProtocolError(f"{kind}: {len(extra)} table frames, {used[0]} referenced")
    return validate(m)


def same_value(a, b) -> bool:
    """a == b for parameter sets whose tables may be ndarrays (dict values recursed; ndarray vs list or ndarray:
    np.array_equal, i.e. Python float == elementwise; anything else: ==)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if a is None or b is None or isinstance(a, dict) or isinstance(b, dict):
            return False
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    return a == b
