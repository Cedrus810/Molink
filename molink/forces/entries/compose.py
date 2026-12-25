"""molink.compose 作为 `openmm_force` force_provider 的 builder(2026-12-22):一份组合配置当实例,`molink run` 的事件调度、
续跑、提交前检查照用。实例格式见 molink/compose/__init__.py。计划打印出来,有 workdir 时另写 <workdir>/compose_plan.json。"""
from __future__ import annotations

import json
import os


def build(instance: dict, system, run: dict | None = None):
    from molink import compose
    run = run or {}
    workdir = run.get("workdir")
    forces, plan = compose.build(instance, system, run.get("positions"), run.get("box"), workdir)
    print(compose.plan_text(plan))

    def write():
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, "compose_plan.json"), "w", encoding="utf-8") as fh:
            json.dump(plan, fh, indent=1, ensure_ascii=False, default=str)
    if workdir and "after_checks" in run:   # `molink run`:续跑的核对通过之后才写,被拒绝时输出目录不变
        run["after_checks"].append(write)
    elif workdir:
        write()
    return forces
