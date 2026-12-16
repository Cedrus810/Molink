"""提交前检查（2026-12-08；docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §4 "JAX 边容量溢出"）。

有的模块只能异步发现自己算错了（jax_mlp：边数超过导出容量时，那一步用的是截断的边，标志异步拷回，下一次力评估
才报错）。runtime 在把结果提交为有效之前——写输出行、写 checkpoint 之前——调 run()，任何一个登记的检查抛错，
这一段就不提交，作业停在上一个有效的 checkpoint。

register(key, fn)：fn() 无参数，出错时抛 RuntimeError（说明写在消息里）；同一 key 只登记一次。
调用点：molink.runtime.segment.SegmentRunner._run（每段 _boundary 之前；SidecarRunner 走同一个循环），
molink.cli 的 force_provider 路径（写 energies.csv 行之前）。没有登记时 run() 什么也不做。

作用域（2026-12-16，docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P1.1）：register(key, fn, scope=tag) 的检查只属于
带这个 tag 的模块实例（MOLINKForce 的 module config 里的 "tag"）。run(scopes) 只跑不带作用域的检查和 scope ∈ scopes 的检查；
scopes_of(context) 从 Context 的 System 里收集 MOLINKForce 的 tag。同进程两个 Context 交错运行时，一个 Context 的模块出错，
另一个 Context 的 runner 不会因此停下。run() 不给 scopes 时跑全部（同以前）。
"""
from __future__ import annotations

import json
from typing import Callable

_checks: dict = {}
_scope: dict = {}


def register(key, fn: Callable[[], None], scope=None) -> None:
    if key not in _checks:
        _checks[key] = fn
        _scope[key] = scope


def unregister(key) -> None:
    _checks.pop(key, None)
    _scope.pop(key, None)


def registered() -> list:
    return list(_checks)


def run(scopes=None) -> None:
    for key, fn in list(_checks.items()):
        sc = _scope.get(key)
        if scopes is None or sc is None or sc in scopes:
            fn()


def scopes_of(context):
    """Context 里 MOLINKForce 各模块 config 的 "tag" 集合;拿不到 molinkforce 时返回 None(= 跑全部检查,不漏查)。"""
    try:
        import molinkforce
    except Exception:  # noqa: BLE001
        return None
    tags = set()
    system = context.getSystem()
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if not molinkforce.MOLINKForce.isinstance(f):
            continue
        f = molinkforce.MOLINKForce.cast(f)
        for k in range(f.getNumModules()):
            try:
                tag = json.loads(f.getModuleConfig(k) or "{}").get("tag")
            except (ValueError, AttributeError):
                tag = None
            if tag:
                tags.add(tag)
    return tags
