"""molink.units.nm:坐标、盒子带单位时换成 nm(np.asarray 会静默丢掉单位)。"""
import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from molink.units import nm

X = np.arange(12.0).reshape(2, 2, 3)


@pytest.mark.parametrize("x", [X, X.tolist(), X * u.nanometer, 10 * X * u.angstrom, [10 * f * u.angstrom for f in X],
                               [[mm.Vec3(*v) for v in f] * u.nanometer for f in X], [[mm.Vec3(*(10 * v)) * u.angstrom for v in f] for f in X],
                               [[[c * u.nanometer for c in v] for v in f] for f in X]])
def test_every_way_to_give_lengths(x):
    out = nm(x)
    assert out.dtype == np.float64 and np.allclose(out, X, rtol=1e-14, atol=0)


def test_other_units_and_none():
    assert nm(None) is None
    with pytest.raises(TypeError):
        nm(X * u.kilojoule_per_mole)
