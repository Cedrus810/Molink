import importlib.util
import os
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "mlp_anchor_reference",
    os.path.join(_HERE, os.pardir, "sdk", "examples", "mlp_anchor", "reference.py"))
_ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ref)

energy_forces_numpy = _ref.energy_forces_numpy
energy_forces_torch = _ref.energy_forces_torch
check_against_finite_difference = _ref.check_against_finite_difference
random_config = _ref.random_config


class TestAnchor2(unittest.TestCase):
    def test_numpy_vs_torch_agree(self):
        pos = random_config(seed=3)
        e_np, f_np = energy_forces_numpy(pos)
        e_t, f_t = energy_forces_torch(pos)
        self.assertAlmostEqual(e_np, e_t, delta=1e-9 * max(1.0, abs(e_np)))
        scale = max(float(np.max(np.abs(f_np))), 1e-30)
        rel = float(np.max(np.abs(f_np - f_t))) / scale
        self.assertLess(rel, 1e-9)

    def test_analytic_matches_finite_difference(self):
        for seed in (7, 11):
            pos = random_config(seed=seed)
            err = check_against_finite_difference(pos)
            self.assertLess(err, 1e-5, f"FD mismatch seed {seed}: {err}")

    def test_determinism(self):
        pos = random_config(seed=5)
        e1, f1 = energy_forces_numpy(pos)
        e2, f2 = energy_forces_numpy(pos)
        self.assertEqual(e1, e2)
        np.testing.assert_array_equal(f1, f2)

    def test_energy_is_sum_of_per_atom_terms(self):
        # per-atom architecture: doubling the system (disjoint blocks) doubles E
        pos = random_config(seed=9)
        e_half, _ = energy_forces_numpy(pos)
        e_double, _ = energy_forces_numpy(np.vstack([pos, pos]))
        self.assertAlmostEqual(e_double, 2.0 * e_half, places=8)


if __name__ == "__main__":
    unittest.main()
