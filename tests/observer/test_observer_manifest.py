"""步 1 验收:observer 组合校验器(正向 + 各负向,无 GPU)。"""

from __future__ import annotations

from pathlib import Path

import pytest

from molink.observer.manifest_v02 import (
    load_instance, load_manifest, validate_instance, validate_manifest)

ROOT = Path(__file__).resolve().parents[2] / "molink" / "observer"
FAKE = load_manifest(ROOT / "manifests" / "fake_observer.yaml")
JAXPBSA = load_manifest(ROOT / "manifests" / "jaxpbsa_observer.yaml")


def test_fake_and_jaxpbsa_manifests_pass():
    assert validate_manifest(FAKE) == []
    assert validate_manifest(JAXPBSA) == []


def test_instance_happy_paths(tmp_path):
    inst = load_instance({
        "atoms": {"indices": [0, 2]},
        "outputs": {"records": {"path": str(tmp_path / "o.csv")}},
        "module": {"config": {"a": 1}},
    })
    assert validate_instance(FAKE, inst) == []  # interval 走 manifest 默认
    inst["atoms"] = {"indices_file": str(tmp_path / "idx.npy")}
    assert validate_instance(FAKE, inst) == []
    inst["atoms"] = None  # 缺省 = 全体系
    assert validate_instance(FAKE, inst) == []


@pytest.mark.parametrize("mutate, where", [
    (lambda m: m.update(abi_version="0.1"), "abi_version"),
    (lambda m: m.update(kind="force_provider"), "kind"),
    (lambda m: m["timing"].update(policy="segment_boundary"), "policy"),
    (lambda m: m["timing"].update(policy="same_step"), "policy"),
    (lambda m: m["inputs"]["snapshot"].update(dtype="float32"), "dtype"),
    (lambda m: m["process"].update(entry="no_colon"), "entry"),
    (lambda m: m["process"].update(model="in_process"), "model"),
    (lambda m: m["resources"]["gpu"].update(critical_path=True), "critical_path"),
    (lambda m: m["resources"]["gpu"]["memory"].update(framework_prealloc=True),
     "framework_prealloc"),
    (lambda m: m["outputs"]["records"].update(sink="parquet"), "sink"),
    (lambda m: m["adapter"].update(type="native_c_abi"), "adapter.type"),
    (lambda m: m["lifecycle"].update(checkpoint="joint"), "checkpoint"),
])
def test_manifest_negatives(mutate, where):
    import copy
    m = copy.deepcopy(FAKE)
    mutate(m)
    errs = validate_manifest(m)
    assert errs, where
    assert any(where in e for e in errs), (where, errs)


def test_instance_negatives(tmp_path):
    base = {"outputs": {"records": {"path": str(tmp_path / "o.csv")}},
            "module": {"config": {}}}
    errs = validate_instance(FAKE, {**base, "atoms": {"indices": [0, 0]}})
    assert any("atoms.indices" in e for e in errs)
    errs = validate_instance(FAKE, {**base, "on_backlog": "drop"})
    assert any("on_backlog" in e for e in errs)
    errs = validate_instance(FAKE, {**base, "on_violation": "warn"})
    assert any("on_violation" in e for e in errs)
    errs = validate_instance(FAKE, {"module": {"config": {}}})
    assert any("outputs.records.path" in e for e in errs)
    errs = validate_instance(FAKE, {**base, "module": {"config": {"s": {1, 2}}}})
    assert any("module.config" in e for e in errs)  # 非 JSON(set)
    no_default = dict(FAKE)
    import copy
    no_default = copy.deepcopy(FAKE)
    no_default["timing"].pop("interval_steps")
    errs = validate_instance(no_default, dict(base))
    assert any("interval_steps" in e for e in errs)


# --- 验收后修复(2026-11-15,Claude;docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md) ---


@pytest.mark.parametrize("key, value", [("interval_steps", "abc"), ("max_pending", 2.5),
                                        ("interval_steps", True)])
def test_non_integer_fields_are_reported_not_raised(key, value):
    """B3:非整数(含字符串、bool)返回错误列表,不抛异常。"""
    import copy
    m = copy.deepcopy(FAKE)
    m["timing"][key] = value
    errs = validate_manifest(m)
    assert any(f"timing.{key}" in e for e in errs)
    m = copy.deepcopy(FAKE)
    m["process"]["cpu_threads"] = "two"
    assert any("cpu_threads" in e for e in validate_manifest(m))


def test_jsonl_sink_requires_path():
    """B4:jsonl 也由父进程写文件,不给路径必须报错。"""
    import copy
    m = copy.deepcopy(FAKE)
    m["outputs"]["records"]["sink"] = "jsonl"
    errs = validate_instance(m, {"module": {"config": {}}})
    assert any("outputs.records.path" in e and "jsonl" in e for e in errs)
