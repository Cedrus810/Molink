"""统一校验器的 v0.2 侧(批次 B|R4)。验收口径 = 契约 §4 的例子都能校验、组合表之外一律报错、v0.1 单测照旧。

覆盖:
  * observer 经分发器走 manifest_v02(两个既有 fixture 通过);
  * periodic_update:契约 §4.2(路径 A,in_process)与 §4.3(路径 B,sidecar + tables + joint)通过;
    segment_steps / mode / outputs.parameters 缺失报错;critical_path 必须 false;
  * force_provider:契约 §4.4(JAX MLP 形态)通过;native_c_abi 必须带 kernel 四节;critical_path 必须 true;
  * kind × policy 组合表之外的组合报错;v0.1 manifest 仍只认 force_provider。
"""

import os
import unittest

from molink.manifest import load_manifest, validate_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V01_EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")
OBSERVER_FAKE = os.path.join(ROOT, "molink", "observer", "manifests", "fake_observer.yaml")
OBSERVER_JAXPBSA = os.path.join(ROOT, "molink", "observer", "manifests", "jaxpbsa_observer.yaml")


def periodic_update_manifest(**overrides):
    """契约 §4.2(openmm-ES 路径 A)原样 + §4.3 的 sidecar 差异由 overrides 打。"""
    m = {
        "abi_version": "0.2",
        "name": "es_umbrella",
        "version": "0.1.0",
        "kind": "periodic_update",
        "timing": {"policy": "segment_boundary", "segment_steps": 500, "update_stride": 1, "mode": "strict"},
        "inputs": {"snapshot": {"fields": ["positions"], "dtype": "float64"}},
        "outputs": {"parameters": {"global": ["s0", "k"]}},
        "process": {"model": "in_process"},
        "adapter": {"type": "openmm_force", "framework": "torch",
                    "options": {"builder": "om_sampling.runtime.openmm_torchforce:build_path_a",
                                "useCUDAGraphs": True}},
        "lifecycle": {"checkpoint": "md_only", "resume": "fresh"},
    }
    for key, value in overrides.items():
        if value is None:
            m.pop(key, None)
        else:
            m[key] = value
    return m


def force_provider_v02_manifest(**overrides):
    """契约 §4.4(JAX MLP 假设形态)原样。"""
    m = {
        "abi_version": "0.2",
        "name": "jax_mlp",
        "version": "0.0.0",
        "kind": "force_provider",
        "timing": {"policy": "same_step"},
        "physics": {"result": ["energy", "forces"], "force_semantics": "conservative_gradient",
                    "energy_units": "kJ/mol", "force_units": "kJ/mol/nm", "position_units": "nm"},
        "process": {"model": "in_process"},
        "resources": {"gpu": {"device": "same_as_md", "critical_path": True,
                              "memory": {"framework_prealloc": False}}},
        "adapter": {"type": "python_callable", "framework": "jax", "options": {"entry": "…"}},
        "startup": {"reuse": "resident"},
    }
    for key, value in overrides.items():
        if value is None:
            m.pop(key, None)
        else:
            m[key] = value
    return m


def errors_of(res, rule_part=""):
    return [d for d in res.errors if rule_part in d.rule]


class TestV02ObserverRouting(unittest.TestCase):
    def test_observer_fixtures_pass_through_dispatcher(self):
        for path in (OBSERVER_FAKE, OBSERVER_JAXPBSA):
            res = validate_manifest(load_manifest(path), subject=path)
            self.assertTrue(res.ok, res.summary())

    def test_observer_bad_policy_reports_via_dispatcher(self):
        m = load_manifest(OBSERVER_FAKE)
        m["timing"]["policy"] = "same_step"
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertTrue(any("timing.policy" in d.rule for d in res.errors), res.summary())


class TestV02PeriodicUpdate(unittest.TestCase):
    def test_contract_4_2_path_a_passes(self):
        res = validate_manifest(periodic_update_manifest())
        self.assertTrue(res.ok, res.summary())

    def test_contract_4_3_path_b_sidecar_passes(self):
        m = periodic_update_manifest(
            timing={"policy": "segment_boundary", "segment_steps": 500, "update_stride": 1, "mode": "async_lagged"},
            outputs={"parameters": {"global": ["s0"],
                                    "tables": [{"force": "metad_cv", "function": "bias"}]}},
            process={"model": "sidecar", "entry": "om_sampling.sidecar.methods:make_method",
                     "cpu_threads": 1,
                     "restart": {"on_crash": "relaunch", "max_relaunch": 3, "replay_pending": True}},
            lifecycle={"checkpoint": "joint", "resume": "replay_pending"},
        )
        res = validate_manifest(m)
        self.assertTrue(res.ok, res.summary())

    def test_segment_steps_required(self):
        m = periodic_update_manifest()
        del m["timing"]["segment_steps"]
        self.assertFalse(validate_manifest(m).ok)

    def test_mode_must_be_labelled(self):
        m = periodic_update_manifest()
        del m["timing"]["mode"]
        res = validate_manifest(m)
        self.assertTrue(any("timing.mode" in d.rule for d in res.errors), res.summary())

    def test_outputs_parameters_required(self):
        res = validate_manifest(periodic_update_manifest(outputs=None))
        self.assertTrue(any("outputs.parameters" in d.rule for d in res.errors), res.summary())

    def test_sidecar_needs_entry(self):
        m = periodic_update_manifest(process={"model": "sidecar"})
        self.assertTrue(any("process.entry" in d.rule for d in errors_of(validate_manifest(m))), "")

    def test_critical_path_must_be_false(self):
        m = periodic_update_manifest()
        m["resources"] = {"gpu": {"critical_path": True}}
        self.assertTrue(any("critical_path" in d.rule for d in validate_manifest(m).errors))

    def test_policy_outside_combo_rejected(self):
        m = periodic_update_manifest()
        m["timing"]["policy"] = "lagged"
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertTrue(any("timing.policy" in d.rule for d in res.errors), res.summary())

    def test_snapshot_fields_enum(self):
        m = periodic_update_manifest()
        m["inputs"]["snapshot"]["fields"] = ["momenta"]
        self.assertTrue(any("inputs.snapshot.fields" in d.rule for d in validate_manifest(m).errors))


class TestV02ForceProvider(unittest.TestCase):
    def test_contract_4_4_jax_mlp_passes(self):
        res = validate_manifest(force_provider_v02_manifest())
        self.assertTrue(res.ok, res.summary())
        # §4.4 例没有 side_effects:按 §3.1 降为 opaque(demote 不是 error)
        self.assertTrue(res.opaque_required, res.summary())

    def test_missing_side_effects_demotes_not_errors(self):
        m = force_provider_v02_manifest()
        m.pop("side_effects", None)
        res = validate_manifest(m)
        self.assertTrue(res.ok)
        self.assertTrue(res.opaque_required)

    def test_native_c_abi_requires_kernel_sections(self):
        m = force_provider_v02_manifest(adapter={"type": "native_c_abi", "framework": "none"})
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        for section in ("buffers", "stages", "variants", "scheduling"):
            self.assertTrue(any(d.rule == section for d in res.errors), section)

    def test_critical_path_must_be_true(self):
        m = force_provider_v02_manifest()
        m["resources"]["gpu"]["critical_path"] = False
        self.assertTrue(any("critical_path" in d.rule for d in validate_manifest(m).errors))

    def test_physics_required(self):
        res = validate_manifest(force_provider_v02_manifest(physics=None))
        self.assertFalse(res.ok)


class TestComboTable(unittest.TestCase):
    def test_v01_manifest_still_force_provider_only(self):
        m = load_manifest(V01_EXAMPLE)
        m["kind"] = "observer"
        self.assertFalse(validate_manifest(m).ok)
        m = load_manifest(V01_EXAMPLE)
        m["kind"] = "periodic_update"
        self.assertFalse(validate_manifest(m).ok)

    def test_observer_segment_boundary_reaches_manifest_v02_message(self):
        """组合表允许 observer+segment_boundary,但实现只锁 lagged 一格:v0.2 校验器的原话要透出来。"""
        m = load_manifest(OBSERVER_FAKE)
        m["timing"]["policy"] = "segment_boundary"
        res = validate_manifest(m)
        self.assertFalse(res.ok)
        self.assertTrue(any("POC 不做" in d.message for d in res.errors), res.summary())

    def test_periodic_update_still_rejected_on_v01(self):
        m = load_manifest(V01_EXAMPLE)
        m["abi_version"] = "0.2"
        m["kind"] = "periodic_update"
        self.assertFalse(validate_manifest(m).ok)  # v0.1 例缺 timing/outputs.parameters 等必填


if __name__ == "__main__":
    unittest.main()
