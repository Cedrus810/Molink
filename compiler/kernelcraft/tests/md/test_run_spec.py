"""V1-0:按 spec 驱动(U2)+ ABI 5 energy partial 连续块(能量分量 > 10 个)。需要 GPU。"""
import copy

import numpy as np
import pytest

from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import session
from kernelcraft.verification import systems
from kernelcraft.verification.reference_md import run_reference

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

SPEC, M, X0, V0, REFS = systems.md_system()


def _with_switches(**on):
    s = copy.deepcopy(SPEC)
    s["execution"]["trace"] = {k: bool(on.get(k, False)) for k in session.TRACE_SWITCHES}
    s["validation"]["nve_steps"] = 20
    return s


def test_switches_control_artifacts():
    full = session.run_spec(LIB, _with_switches(**{k: True for k in session.TRACE_SWITCHES}),
                            M, X0, V0, refs=REFS)
    assert full["nsteps"] == 20                                   # 缺省步数 = validation.nve_steps
    assert set(full["artifacts"]) == {"plan.ir.json", "plan.ir.dot", "trace_report.json"}
    assert {"timeline", "buffer_lifetimes", "write_counts"} <= set(
        __import__("json").loads(full["artifacts"]["trace_report.json"]))
    assert full["validation"]["tolerance_policy"]["version"] == "0.1.0"

    none = session.run_spec(LIB, _with_switches(), M, X0, V0, refs=REFS)
    assert set(none["artifacts"]) == {"trace_report.json"}
    tr = __import__("json").loads(none["artifacts"]["trace_report.json"])
    assert not ({"timeline", "buffer_lifetimes", "write_counts"} & set(tr))
    assert none["result"]["trace"]["timeline_ms"] is None


def test_many_energy_partials_abi5():
    """12 个力算子(> V0 上限 10):能量记录仍与 CPU 参考一致(容差同 tests/md 依据,1e-9)。"""
    s = copy.deepcopy(SPEC)
    extra = [{"name": f"cvd{k}", "type": "cv_distance_bias", "kind": "force_provider",
              "params": {"i": k, "j": 32 + k, "k": 5.0, "d0": 0.8},
              "inputs": [{"buffer": "positions", "epoch": "t"}],
              "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
             for k in range(8)]
    s["operators"] = s["operators"][:4] + extra + s["operators"][4:]
    s["contract"]["operators_declared"] = [o["name"] for o in s["operators"]]
    assert sum(o["kind"] == "force_provider" for o in s["operators"]) == 12
    g = session.run_spec(LIB, s, M, X0, V0, nsteps=50, record_every=10, refs=REFS)
    c = run_reference(s, M, X0, V0, 50, record_every=10, refs=REFS)
    for k in ("energy_total@t+1", "kinetic_energy@t+1"):
        a, b = g["result"]["records"][k], c["records"][k]
        assert np.max(np.abs(a - b)) <= 1e-9 * np.max(np.abs(b)), k
