"""单算子 GPU 求值 + 与 CPU oracle 对照(03 批次 3 cross_check;04 §2.1)。

三方咬合:解析式(tests/oracle 的手算值)× CPU oracle × GPU kernel。本模块提供
GPU 一侧:gpu_evaluate() 与 oracle.evaluate() 同签名、同返回结构,
compare() 给出两者的相对差。

每次调用自建自拆设备内存——这是批次 3 的单算子对照工具,不是执行器
(执行器属批次 4,Python 不进每 step 关键路径,RFC §12.1)。
"""
from __future__ import annotations

import ctypes as C

import numpy as np

from ..backends.cuda import binding_table as bt
from ..operators import oracle


class Dev:
    """一块设备内存;with 语句结束时释放。"""

    def __init__(self, lib, host=None, nbytes=None):
        self.lib = lib
        self.ptr = C.c_void_p()
        if host is not None:
            host = np.ascontiguousarray(host)
            nbytes = host.nbytes
        self.nbytes = int(nbytes)
        lib.call("kc_malloc", C.byref(self.ptr), max(self.nbytes, 8))
        if host is not None:
            lib.call("kc_h2d", self.ptr, host.ctypes.data, self.nbytes)
        else:
            lib.call("kc_memset0", self.ptr, max(self.nbytes, 8))

    def get(self, dtype, shape):
        out = np.empty(shape, dtype=dtype)
        self.lib.call("kc_d2h", out.ctypes.data, self.ptr, out.nbytes)
        return out

    def free(self):
        if self.ptr:
            self.lib.call("kc_free", self.ptr)
            self.ptr = C.c_void_p()


class Pool:
    def __init__(self, lib):
        self.lib, self.bufs = lib, []

    def __call__(self, host=None, nbytes=None):
        d = Dev(self.lib, host, nbytes)
        self.bufs.append(d)
        return d

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for d in self.bufs:
            d.free()


def exclusion_csr(n, bonds):
    """1-2 排除 CSR(每行升序、去重)。"""
    rows = [set() for _ in range(n)]
    for i, j in np.asarray(bonds, dtype=np.int64).reshape(-1, 2):
        rows[i].add(int(j))
        rows[j].add(int(i))
    ptr = np.zeros(n + 1, dtype=np.int32)
    idx = []
    for i, r in enumerate(rows):
        idx.extend(sorted(r))
        ptr[i + 1] = len(idx)
    return ptr, np.asarray(idx if idx else [0], dtype=np.int32)


def _i32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.int32))


def _table(t):
    return t["indices"] if isinstance(t, dict) else t


def gpu_evaluate(lib, op_type, params, positions, box=None, bonds=()):
    """与 oracle.evaluate 同返回结构;索引表只接受 {"indices": [...]} 内联形态。"""
    x = np.ascontiguousarray(positions, dtype=np.float64)
    n = len(x)
    with Pool(lib) as dev:
        dx = dev(x)
        dbox = dev(bt.pack_box(box)).ptr if box is not None else None
        f = dev(nbytes=x.nbytes)
        lib.call("kc_force_zero", f.ptr, n)
        e = dev(nbytes=8)
        rec = dev(nbytes=8)
        records = {}
        if op_type == "harmonic_bond":
            b = _i32(bonds).reshape(-1, 2)
            es = dev(nbytes=8 * len(b))
            lib.call("kc_harmonic_bond", dx.ptr, dbox, dev(b).ptr, len(b), n,
                     params["k"], params["r0"], f.ptr, es.ptr, e.ptr)
        elif op_type == "lj_cutoff":
            ptr, idx = exclusion_csr(n, bonds)
            es = dev(nbytes=8 * n)
            lib.call("kc_lj_cutoff", dx.ptr, dbox, dev(ptr).ptr, dev(idx).ptr, n,
                     params["epsilon"], params["sigma"], params["cutoff"],
                     f.ptr, es.ptr, e.ptr)
        elif op_type == "cv_distance_bias":
            lib.call("kc_cv_distance_bias", dx.ptr, dbox, n, params["i"], params["j"],
                     params["k"], params["d0"], f.ptr, e.ptr, rec.ptr)
        elif op_type == "cv_contact_bias":
            ga, gb = _i32(_table(params["group_a"])), _i32(_table(params["group_b"]))
            ss = dev(nbytes=8 * len(ga) * len(gb))
            lib.call("kc_cv_contact_bias", dx.ptr, dbox, dev(ga).ptr, len(ga),
                     dev(gb).ptr, len(gb), n, params["r0"], params["p"], params["k"],
                     params["c0"], f.ptr, ss.ptr, rec.ptr, e.ptr)
        elif op_type == "rmsd_observer":
            g = _i32(_table(params["group"]))
            ref = np.ascontiguousarray(params["ref_file"], dtype=np.float64)
            lib.call("kc_rmsd_observer", dx.ptr, dev(g).ptr, len(g), n, dev(ref).ptr,
                     rec.ptr)
            lib.call("kc_sync")
            return {"energy": None, "forces": None,
                    "records": {"rmsd": float(rec.get(np.float64, 1)[0])}}
        else:
            raise ValueError(f"gpu_evaluate 不覆盖 type {op_type!r}")
        lib.call("kc_sync")
        if op_type in ("cv_distance_bias", "cv_contact_bias"):
            records["cv_value"] = float(rec.get(np.float64, 1)[0])
        return {"energy": float(e.get(np.float64, 1)[0]),
                "forces": f.get(np.float64, x.shape), "records": records}


def compare(lib, op_type, params, positions, box=None, bonds=()):
    """GPU 与 oracle 的相对差:力相对 max|F_oracle|,能量/record 相对自身。"""
    g = gpu_evaluate(lib, op_type, params, positions, box=box, bonds=bonds)
    o = oracle.evaluate(op_type, params, positions, box=box, bonds=bonds)
    out = {}
    if o["forces"] is not None:
        out["forces"] = float(np.max(np.abs(g["forces"] - o["forces"]))
                              / np.max(np.abs(o["forces"])))
        out["energy"] = abs(g["energy"] - o["energy"]) / abs(o["energy"])
    for k, v in o["records"].items():
        out[k] = abs(g["records"][k] - v) / max(abs(v), 1e-300)
    return out
