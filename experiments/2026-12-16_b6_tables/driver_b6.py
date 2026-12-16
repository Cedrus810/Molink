"""--driver(2026-12-16,B6):本地 MetaD 实验的 8 粒子链(LangevinMiddle 300 K,CUDA mixed + DeterministicForces),
schedule report 50 / update 100 / save 250(PLAN P0.3 的事件调度)。"""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "_lm_driver", "/home/ruigengji/molink/experiments/2026-12-16_kc_local_metad/driver.py")
_lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lm)


def build(manifest, instance):
    b = _lm.build(manifest, instance)
    b["schedule"] = {"report": 50, "update": 100, "save": 250}
    return b
