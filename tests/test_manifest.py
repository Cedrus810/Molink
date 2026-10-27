import os
import unittest

from molink.manifest import load_manifest, validate_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")


def base_manifest(**overrides):
    m = load_manifest(EXAMPLE)
    for key, value in overrides.items():
        if value is None:
            m.pop(key, None)
        else:
            m[key] = value
    return m


class TestManifest(unittest.TestCase):
    def test_example_manifest_is_valid_and_not_opaque(self):
        res = validate_manifest(load_manifest(EXAMPLE), subject=EXAMPLE)
        self.assertTrue(res.ok, res.summary())
        self.assertFalse(res.opaque_required, res.summary())

    def test_missing_side_effects_demotes_to_opaque(self):
        res = validate_manifest(base_manifest(side_effects=None))
        self.assertTrue(res.ok)                 # demotion is not an error
        self.assertTrue(res.opaque_required)    # but forces opaque mode (ARCH 5.1)

    def test_partial_side_effects_demotes(self):
        res = validate_manifest(base_manifest(side_effects={"atom_order": "openmm_order_preserved"}))
        self.assertTrue(res.opaque_required)

    def test_time_policy_previous_step_is_hard_error(self):
        m = base_manifest()
        m["physics"]["time_policy"] = "previous_step"
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertFalse(res.opaque_required)   # error, not demotion

    def test_time_policy_null_is_hard_error(self):
        m = base_manifest()
        m["physics"]["time_policy"] = None
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertFalse(res.opaque_required)

    def test_invalid_update_interval_steps_is_error(self):
        m = base_manifest()
        for bad in (0, -1, "1", 1.5, True):
            m["physics"]["update_interval_steps"] = bad
            res = validate_manifest(m)
            self.assertFalse(res.ok, f"update_interval_steps={bad!r} must be rejected")
        m["physics"]["update_interval_steps"] = 3
        self.assertTrue(validate_manifest(m).ok)

    def test_null_side_effect_values_demote_to_opaque(self):
        m = base_manifest()
        m["side_effects"] = dict.fromkeys(m["side_effects"])
        res = validate_manifest(m)
        self.assertTrue(res.ok)                 # demotion is not an error
        self.assertTrue(res.opaque_required)    # but counts as undeclared
        m["side_effects"]["atom_order"] = "openmm_order_preserved"
        self.assertTrue(validate_manifest(m).opaque_required)  # rest still null
        m = base_manifest()
        m["side_effects"]["pbc"] = ""
        self.assertTrue(validate_manifest(m).opaque_required)  # empty string too

    def test_bad_buffer_owner(self):
        m = base_manifest()
        m["buffers"]["positions"]["owner"] = "nobody"
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertTrue(any("positions" in str(d) for d in res.errors))

    def test_openmm_owned_write_buffer_warns(self):
        m = base_manifest()
        m["buffers"]["positions"]["access"] = "write"
        res = validate_manifest(m)
        self.assertTrue(res.ok)
        self.assertTrue(any("writable" in str(w) for w in res.warnings))

    def test_stage_cycle_is_error(self):
        m = base_manifest()
        m["stages"] = [
            {"id": "a", "outputs": ["x"], "needs": ["b"]},
            {"id": "b", "outputs": ["y"], "needs": ["a"]},
        ]
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertTrue(any("cycle" in str(d) for d in res.errors))

    def test_unknown_abi_rejected(self):
        m = base_manifest()
        m["abi_version"] = "9.9"
        self.assertFalse(validate_manifest(m).ok)

    def test_missing_required_key(self):
        m = base_manifest(compatibility=None)
        self.assertFalse(validate_manifest(m).ok)


if __name__ == "__main__":
    unittest.main()
