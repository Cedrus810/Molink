"""StepIR 顶层结构(06 §1.5)。

计划层工件不含 spec 路径/时戳/主机名(I8);meta 只有 created_by_pass_set。
身份 = schema_version + run_id(D-5,不用 hash)。
"""
from __future__ import annotations

SCHEMA_VERSION = "0"

_CARRIED_IN_STATES = ("positions", "velocities", "forces", "box")


def new_step_ir(run_id):
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "meta": {"created_by_pass_set": []},
        "buffers": [],
        "operators": [],
        "edges": [],
        "topo_order": [],
        "epoch_table": {},
        "liveness": {},
        "effect_matrix": {},
        "accumulation_policies": {},
        "alias_same_instance_ops": [],
        "diagnostics": [],
    }


def add_pass(ir, name):
    """记录 pass 执行序(meta.created_by_pass_set;执行序,非字母序)。"""
    ir["meta"]["created_by_pass_set"].append(f"{name}@0")


def carried_in_instances():
    """计划携带输入(05 §2):V0 合法集恰为四个状态实例 @t。"""
    return {f"{name}@t" for name in _CARRIED_IN_STATES}
