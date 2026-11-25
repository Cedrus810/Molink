"""任务 2(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md):第二个模型 pair_mlp 走同一套导出工具,不改工具代码。
运行:JAX_PLATFORMS=cpu openmm_dev/bin/python -m pytest tests/test_jaxmlp_pair_mlp.py -q -p no:cacheprovider
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from molink.jaxmlp import export  # noqa: E402
from molink.jaxmlp.models import pair_mlp  # noqa: E402

SYM = list("OHHOHH")


@pytest.fixture
def model(tmp_path):
    p = tmp_path / "p.npz"
    pair_mlp.make_params(str(p), species=["O", "H"], seed=0)
    return pair_mlp.load({"params": str(p)}, SYM)


def _pos(seed, box=1.2, n=6):
    return np.random.default_rng(seed).uniform(0, box, (n, 3))


def test_unknown_element(tmp_path):
    p = tmp_path / "p.npz"
    pair_mlp.make_params(str(p), species=["O", "H"], seed=0)
    with pytest.raises(ValueError, match="C"):
        pair_mlp.load({"params": str(p)}, ["O", "C"])


def test_reference_grad_matches_fd(model):
    """reference 的力 = −∂E/∂x:对 float64 能量做中心有限差分(h = 1e-5 nm)。
    截断误差 ~h²·|E'''| / 6;本模型最陡的项 A·exp(−r/0.03),在 r ≥ 0.1 nm 时 |E'''| ≲ A/0.03³·e^(−3.3) ≈ 1.4e5,
    截断误差 ≲ 2e-6;取判据 1e-5·max(1, max|F|)。"""
    box = np.eye(3) * 1.2
    pos = _pos(1)
    e, f = pair_mlp.reference(model, pos, box)
    h = 1e-5
    for a in range(6):
        for k in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[a, k] += h
            pm[a, k] -= h
            fd = -(pair_mlp.reference(model, pp, box)[0] - pair_mlp.reference(model, pm, box)[0]) / (2 * h)
            assert abs(fd - f[a, k]) <= 1e-5 * max(1.0, np.abs(f).max()), (a, k, fd, f[a, k])


@pytest.mark.parametrize("cap2", [None, 15])
def test_export_matches_reference(model, cap2):
    """导出函数(选对、压实、空槽填充都由工具做)与 reference(暴力对表)一致。
    reference 用导出函数实际看到的坐标(float32 → float64)算;剩下的是 float32 坐标差与 float32 输出的舍入。"""
    box = np.eye(3) * 1.2
    pos = _pos(2)
    fn, _ = export.make_fn(model, 6, 15, True, cap2)
    pairs = export.brute_pairs(pos, box, model.rcut_nm)
    buf = np.zeros((15, 2), np.int32)
    buf[:len(pairs)] = pairs
    f, e, flag = jax.jit(fn)(pos.astype(np.float32), buf, np.array([0, len(pairs), 15], np.int32), box,
                             np.zeros((6, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    p32 = pos.astype(np.float32).astype(np.float64)
    e_ref, f_ref = pair_mlp.reference(model, p32, box)
    assert int(flag[0]) == 0
    # 导出函数在 float32 里减坐标、reference 在 float64 里减:能量的一阶舍入上界 2^-24·max|x|·Σ‖F‖(4 倍余量)
    bound = 4 * 2.0 ** -24 * np.abs(p32).max() * np.linalg.norm(f_ref, axis=1).sum()
    assert abs(float(e[0]) - e_ref) <= bound + 1e-12 * abs(e_ref), (float(e[0]), e_ref, bound)
    assert np.abs(np.asarray(f, np.float64) - f_ref).max() <= 1e-5 * max(1.0, np.abs(f_ref).max())


def test_many_empty_slots_finite(model):
    """容量远大于对数:空槽由工具填成 (2·rcut, 0, 0),pair_mlp 不自己防 r = 0,力仍有限。"""
    pos = np.array([[0.1, 0.1, 0.1], [0.25, 0.1, 0.1], [2.0, 2.0, 2.0], [2.1, 2.0, 2.0], [3.0, 3, 3], [3.0, 3.2, 3.0]])
    fn, _ = export.make_fn(model, 6, 64, False, None)
    pairs = export.brute_pairs(pos, None, model.rcut_nm)
    buf = np.zeros((64, 2), np.int32)
    buf[:len(pairs)] = pairs
    f, e, _ = jax.jit(fn)(pos.astype(np.float32), buf, np.array([0, len(pairs), 64], np.int32), np.eye(3),
                          np.zeros((6, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    assert np.isfinite(np.asarray(f)).all() and np.isfinite(float(e[0]))
