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

模块自己的状态检查（2026-12-22，docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md §3.2）：scopes_of(context) 返回的集合还记着
这个 Context；run(scopes) 除了上面登记的检查，还对其中每个 MOLINKForce 调 checkModuleStatuses(context)，由插件逐个调模块的
可选符号 molink_module_check_status。所以新模块只要导出这个符号就会被检查，不用登记、不用 tag，也只查这个 Context 自己的
实例。登记的检查留给没有这个符号的旧模块库。插件没有 checkModuleStatuses（2026-12-22 之前的构建）时只跑登记的检查。
"""
from __future__ import annotations

import json
import weakref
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


class Scopes(set):
    """scopes_of 的返回值：tag 集合，外加这个 Context 与它的 System 里 MOLINKForce 的下标（弱引用，不延长 Context 寿命）。"""

    def __init__(self, tags=(), context=None, forces=()):
        super().__init__(tags)
        self._context = weakref.ref(context) if context is not None else None
        self._forces = tuple(forces)

    def check_modules(self) -> None:
        context = self._context() if self._context is not None else None
        if context is None or not self._forces:
            return
        import molinkforce
        system = context.getSystem()
        for i in self._forces:
            f = molinkforce.MOLINKForce.cast(system.getForce(i))
            try:
                f.checkModuleStatuses(context)
            except Exception as e:  # noqa: BLE001 - SWIG raises Exception(OpenMMException text)
                raise RuntimeError(f"force {i}: {e}; the results since the last checkpoint are not committed") from None


def run(scopes=None) -> None:
    for key, fn in list(_checks.items()):
        sc = _scope.get(key)
        if scopes is None or sc is None or sc in scopes:
            fn()
    if isinstance(scopes, Scopes):
        scopes.check_modules()


def scopes_of(context):
    """Context 里 MOLINKForce 各模块 config 的 "tag" 集合(Scopes);拿不到 molinkforce 时返回 None(= 跑全部检查,不漏查)。"""
    try:
        import molinkforce
    except Exception:  # noqa: BLE001
        return None
    tags, forces = set(), []
    system = context.getSystem()
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if not molinkforce.MOLINKForce.isinstance(f):
            continue
        f = molinkforce.MOLINKForce.cast(f)
        if hasattr(f, "checkModuleStatuses"):
            forces.append(i)
        for k in range(f.getNumModules()):
            try:
                tag = json.loads(f.getModuleConfig(k) or "{}").get("tag")
            except (ValueError, AttributeError):
                tag = None
            if tag:
                tags.add(tag)
    return Scopes(tags, context, forces)
