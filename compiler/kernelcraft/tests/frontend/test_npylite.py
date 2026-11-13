"""npylite 单测:零依赖 .npy/.npz 读写的正确性(P113 与夹具共同依赖它)。"""
import pytest

from kernelcraft.api import npylite


def test_f8_header_roundtrip():
    data = npylite.npy_bytes([1.0, 2.0, 3.0], (3,))
    descr, shape, off = npylite.read_npy_header(data)
    assert descr == "<f8" and shape == (3,)
    assert off % 64 == 0  # npy 1.0 规范:头 + 数据 64 字节对齐


def test_multidim_shape():
    data = npylite.npy_bytes([float(i) for i in range(9)], (3, 3))
    _descr, shape, _off = npylite.read_npy_header(data)
    assert shape == (3, 3)


def test_i8_roundtrip():
    vals = (5, 0, 1023, 2**62)
    data = npylite.npy_bytes(list(vals), (4,), "<i8")
    assert npylite.read_i8(data) == vals


def test_npz_members():
    a = npylite.npy_bytes([1.0], (1,))
    b = npylite.npy_bytes([2.0, 3.0], (2,))
    blob = npylite.npz_bytes({"positions": a, "velocities": b})
    assert npylite.read_npz_member(blob, "positions")[:2] == ("<f8", (1,))
    assert npylite.read_npz_member(blob, "velocities.npy")[:2] == ("<f8", (2,))


def test_bad_magic_rejected():
    with pytest.raises(ValueError):
        npylite.read_npy_header(b"NOTNPY" + b"\x00" * 64)


def test_bad_dtype_rejected():
    with pytest.raises(ValueError):
        npylite.npy_bytes([1.0], (1,), "<f4")
