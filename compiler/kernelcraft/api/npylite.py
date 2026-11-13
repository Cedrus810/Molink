"""零依赖 .npy/.npz 读写(批次 0:P113 文件头检查 + 测试夹具)。

只支持 V0 实际用到的子集:小端 float64('<f8')与 int64('<i8')、C 序、
npy 1.0 版文件头。测试用它写夹具;validate 用它读头(判 dtype/shape),
不需要 numpy——openmm_dev 有 numpy,但登录节点纪律是"无 GPU/无依赖也可跑"。

npy 1.0 布局:magic(6) + 版本(2) + 小端 uint16 header 长度(2) +
header dict 文本(空格补齐、\\n 结尾,总长使 10+hlen 为 64 的倍数)+ 数据。
"""
from __future__ import annotations

import ast
import io
import struct
import zipfile

MAGIC = b"\x93NUMPY"
_DTYPES = {"<f8": ("d", 8), "<i8": ("q", 8)}


def npy_bytes(flat, shape, dtype="<f8"):
    """打包一维数据为 npy 字节。flat 长度必须等于 shape 各维之积。"""
    if dtype not in _DTYPES:
        raise ValueError(f"npylite 只支持 {_DTYPES},收到 {dtype!r}")
    fmt, _w = _DTYPES[dtype]
    n = 1
    for s in shape:
        n *= int(s)
    if len(flat) != n:
        raise ValueError(f"flat 长度 {len(flat)} != shape {shape} 之积 {n}")
    dims = "".join(f"{int(s)}," for s in shape)
    header = (
        "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }" % (dtype, dims)
    ).encode("ascii")
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + b" " * pad + b"\n"
    return MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack(
        "<%d%s" % (n, fmt), *flat
    )


def read_npy_header(data):
    """返回 (descr, shape, data_offset);只读头,不解数据。"""
    if data[:6] != MAGIC:
        raise ValueError("不是 npy 文件(magic 不符)")
    major, _minor = data[6], data[7]
    if major != 1:
        raise ValueError(f"只支持 npy 1.0,实际主版本 {major}")
    hlen = struct.unpack("<H", data[8:10])[0]
    header = data[10:10 + hlen].decode("ascii").strip().rstrip(",")
    meta = ast.literal_eval(header)
    return meta["descr"], tuple(meta["shape"]), 10 + hlen


def read_i8(data):
    """读整个 '<i8' 一维数组(索引表用)。"""
    descr, shape, off = read_npy_header(data)
    if descr != "<i8" or len(shape) != 1:
        raise ValueError(f"期望一维 <i8,实际 {descr} {shape}")
    n = shape[0]
    return struct.unpack("<%dq" % n, data[off:off + 8 * n])


def npz_bytes(members):
    """members: {name: npy_bytes};name 无 .npy 后缀时自动补。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name, data in members.items():
            z.writestr(name if name.endswith(".npy") else name + ".npy", data)
    return buf.getvalue()


def read_npz_member(data, member):
    """返回 (descr, shape, data_offset)。member 无 .npy 后缀时自动补。"""
    name = member if member.endswith(".npy") else member + ".npy"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return read_npy_header(z.read(name))
