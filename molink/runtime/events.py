"""通用事件调度（2026-12-16；docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P0.3）。

调用方分别给出三类事件的步号，MOLINK 按步号执行：
  report  写一行输出（energies.csv 等）
  update  进程内方法更新力（molink.runtime.local_methods 的 boundary：沉积、换表……），新力管 (step, 下一个 update]
  save    恢复点（checkpoint + 方法状态 + state.json）
每类可以是周期 N（N、2N、3N……，从第 0 步起算的绝对步号），也可以是显式步号列表。续跑时仍按绝对步号算，
不会因为续跑起点不同而漂移。同一步上有多类事件时，顺序固定为 report → update → save：
报告记录的是这一步、更新之前的状态；保存放在最后，所以恢复点已经包含这一步的全部事件，续跑时不会重做。
"""
from __future__ import annotations

ORDER = ("report", "update", "save")
# 只有 `molink run` 的组合作业认识 observe(多模型集成、边的 GPU 统计;docs/DESIGN_2026-12-22_COMMITTEE.md、DESIGN_2026-12-23_BUFFER_STATS.md)和 states(多个 Hamiltonian 的能量;
# docs/DESIGN_2026-12-23_STATES.md):在 report 之后、update 之前,
# 看到的是这一步的坐标、更新之前的力。别的 runner 遇到它照旧报“不认识的事件”。
# replace(2026-12-23,组合配置的 replace;docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md):输出之后换模块、再保存,恢复点里已经是换过的。
ORDER_OBSERVE = ("report", "observe", "states", "update", "replace", "save")


class EventSchedule:
    def __init__(self, spec: dict, order=ORDER):
        self.periods, self.lists, self.order = {}, {}, tuple(order)
        for name, v in spec.items():
            if name not in self.order:
                raise ValueError(f"unknown event {name!r} (events: {list(self.order)})")
            if isinstance(v, bool):
                raise ValueError(f"event {name!r}: {v!r} is neither a period nor a list of steps")
            if isinstance(v, int):
                if v < 1:
                    raise ValueError(f"event {name!r}: period {v} < 1")
                self.periods[name] = v
            elif isinstance(v, (list, tuple)) and all(isinstance(s, int) and not isinstance(s, bool) and s >= 1
                                                     for s in v):
                self.lists[name] = sorted(set(v))
            else:
                raise ValueError(f"event {name!r}: {v!r} is neither a period >= 1 nor a list of steps >= 1")

    def spec(self) -> dict:
        """规范化的调度(周期或去重排序后的步号表),给续跑比对运行协议用(2026-12-16)。"""
        return {n: (self.periods[n] if n in self.periods else list(self.lists[n])) for n in self.names()}

    def names(self) -> list:
        return [n for n in self.order if n in self.periods or n in self.lists]

    def next_after(self, step: int) -> int | None:
        """step 之后（不含 step）最近的事件步；没有更多事件时 None。"""
        cands = [(step // p + 1) * p for p in self.periods.values()]
        for lst in self.lists.values():
            cands += [s for s in lst if s > step][:1]
        return min(cands) if cands else None

    def events_at(self, step: int) -> list:
        """step 上的事件，按 ORDER 排序。"""
        out = []
        for n in self.order:
            if (n in self.periods and step % self.periods[n] == 0) or (n in self.lists and step in self.lists[n]):
                out.append(n)
        return out
