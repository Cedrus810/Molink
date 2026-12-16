"""MD 进程内的本地方法（2026-12-16；用户："继续做就行了"）：给 `molink run` 的 force_provider 路径用。

force_provider 的 builder（如 kernelcraft_region 的 MetaD 表）可以登记一个方法对象，用来在段边界更新自己的力。
runtime 只负责调用时机和续跑，方法怎么算由方法自己负责（RUNTIME_DESIGN §7.3，同 LocalTables）。方法对象的接口：
  name                       唯一名字（存盘时数组键的前缀）
  start(context, outdir, step, state, report)
                             Context 建好、初态或 checkpoint 装好之后调一次。state 为 None 表示从头跑；
                             否则是续跑时从 local_<step>.npz 读回的 {键: ndarray}。report 是段长（步）。
  boundary(context, step)    每段结束、写完 energies.csv 那一行之后、写 checkpoint 之前调用；
                             方法在这里更新力（如沉积山丘、换表），新力管 (step, step + report]。
  state() -> {键: ndarray}   随 checkpoint 存进 local_<step>.npz；state.json 里记这个文件名。
  validate(state)            可选。续跑时在改写任何输出之前调用，状态不属于当前方法时抛异常（2026-12-16，P0.1）。
register(m)：builder 调用。take()：runtime 在 attach 之后调用，取走全部方法并清空，免得同一进程里下一次 attach
把上一次的方法带进来。
"""
from __future__ import annotations

_methods: list = []


def register(method) -> None:
    if any(m.name == method.name for m in _methods):
        raise ValueError(f"local method {method.name!r} registered twice")
    _methods.append(method)


def take() -> list:
    out = list(_methods)
    _methods.clear()
    return out
