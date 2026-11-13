"""Edge 构造(06 §1.4;字段名逐字对齐 ARCH §6.2)。"""
from __future__ import annotations

EDGE_TYPES = ("RAW", "WAR", "WAW", "PHYSICAL")  # V0 产生集(01 §1);EVENT/COLLECTIVE 预留

MARKERS = (None, "force_boundary")  # V0 marker 全集(06 §1.4)


def make_edge(src, dst, type_, state_epoch, instance, marker=None,
              required_memory_visibility="kernel"):
    if type_ not in EDGE_TYPES:
        raise ValueError(f"非法 Edge type:{type_!r}")
    if marker not in MARKERS:
        raise ValueError(f"非法 marker:{marker!r}")
    return {
        "src": src,
        "dst": dst,
        "type": type_,
        "state_epoch": state_epoch,
        "required_memory_visibility": required_memory_visibility,
        "marker": marker,
        "instance": instance,  # V0 补充字段(06 §1.4);Verifier 诊断引用
    }
