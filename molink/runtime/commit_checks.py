"""提交前检查（2026-12-08；docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §4 "JAX 边容量溢出"）。

有的模块只能异步发现自己算错了（jax_mlp：边数超过导出容量时，那一步用的是截断的边，标志异步拷回，下一次力评估
才报错）。runtime 在把结果提交为有效之前——写输出行、写 checkpoint 之前——调 run()，任何一个登记的检查抛错，
这一段就不提交，作业停在上一个有效的 checkpoint。

register(key, fn)：fn() 无参数，出错时抛 RuntimeError（说明写在消息里）；同一 key 只登记一次。
调用点：molink.runtime.segment.SegmentRunner._run（每段 _boundary 之前；SidecarRunner 走同一个循环），
molink.cli 的 force_provider 路径（写 energies.csv 行之前）。没有登记时 run() 什么也不做。
"""
from __future__ import annotations

from typing import Callable

_checks: dict = {}


def register(key, fn: Callable[[], None]) -> None:
    _checks.setdefault(key, fn)


def unregister(key) -> None:
    _checks.pop(key, None)


def registered() -> list:
    return list(_checks)


def run() -> None:
    for fn in list(_checks.values()):
        fn()
