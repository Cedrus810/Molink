"""自动标定缓存(M-D 第二段 D6):身份逐字段比对、文件名由身份字段拼成(不用 hash)。无 GPU;
"换机器自动重标 / 同机直接读"的实测在冒烟里(180 / 181)。"""
from kernelcraft.analysis import calib_cache as cc

A = {"gpu_name": "NVIDIA GeForce RTX 2080 Ti", "n_sm": 68, "compute_capability": "7.5",
     "driver_version": "615.71.09", "kernelcraft_abi": 11}


def test_diff_identity_field_by_field():
    assert cc.diff_identity(A, dict(A)) == []
    b = dict(A, driver_version="580.196.07")
    assert cc.diff_identity(A, b) == [("driver_version", "615.71.09", "580.196.07")]
    c = dict(A, n_sm=170, gpu_name="NVIDIA GeForce RTX 5090")
    assert [k for k, _x, _y in cc.diff_identity(A, c)] == ["gpu_name", "n_sm"]


def test_cache_path_readable(tmp_path):
    p = cc.cache_path(A, tmp_path)
    assert p.parent == tmp_path
    assert p.name == "NVIDIA-GeForce-RTX-2080-Ti_68_7.5_615.71.09_11.json"
    assert cc.cache_path(dict(A, driver_version="580.196.07"), tmp_path) != p
