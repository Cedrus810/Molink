"""R0 接口定稿(docs/RUNTIME_DESIGN.md §7.3/§7.4,用户 2026-11-11 "可以 先 落盘")。

runner 对使用者要的东西,全部从 openmm-ES 现有代码里读出来整理,不新增抽象:
SegmentRunner 原来通过 `self.bias`(PathABias)用到的东西拆成四个接口,worker 侧方法接口本身不变
(on_sample / prepare / on_commit / state / load,可选 summary / on_round / on_walker_sample /
per_walker_targets),方法专用的写死点改为 MethodSpec 声明。

用法上全部鸭子类型:runner 不做 isinstance 检查;这些类是契约文档与可选基类。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


class Readout:
    """读数:边界上从 State 算 CV(float64)。

    必需:cv_names: list[str]、cv_units: list[str]、values_from_state(state) -> list[float]
    可选:aux_names: list[str] 与 aux_from_state(state) -> list[float](eABF 的 λ,进 colvar 列与
         CV_SAMPLE 的 aux 块;名字沿用 openmm-ES 的 "lambda" 键)、
         metric_from_state(state) -> list[list[float]](string 方法的 metric,进 CV_SAMPLE 的 metric 块)。
    (现:openmm-ES bias.cv_values_from_state / aux / metric_source。)
    """

    cv_names: list
    cv_units: list

    def values_from_state(self, state) -> list:
        raise NotImplementedError

    def aux_from_state(self, state) -> list:      # optional
        raise NotImplementedError

    def metric_from_state(self, state) -> list:   # optional
        raise NotImplementedError


class CommitTarget:
    """提交落点:由力的适配器实现(TorchForce / CustomCVForce / MOLINKForce 各一个)。

    必需:parameters(context) -> {global: value}、set_parameters(context, values) -> None
    可选:tables: {表名: 当前值}(表方法,如 MetaD;RESULT 参数里与表名相同的键走 set_table)、
         set_table(context, name, values) -> None、force_backend: str(非 "torch" 时记入 identity.json
         的 platform 节,现:PathAMolink.backend)。
    (现:openmm-ES bias.parameters / bias.set_parameters / metad.values / metad.set_values。)
    """

    tables: dict = {}

    def parameters(self, context) -> dict:
        raise NotImplementedError

    def set_parameters(self, context, values: dict) -> None:
        raise NotImplementedError

    def set_table(self, context, name: str, values) -> None:   # optional (tables 非空时)
        raise NotImplementedError


class Identity:
    """续跑身份里属于使用者的那几节:identity_sections() 返回 {"cvs": …, "biases": …}(键固定,节内的
    内容是使用者的事);runner 照旧加 "run"、"platform" 两节。identity.json 的结构不变。
    (现:openmm-ES 的 _cv_identity / _bias_identity,连同 metad.spec 的表 bias 一起进 biases 节。)
    """

    def identity_sections(self) -> dict:
        raise NotImplementedError


class LocalSchedule:
    """本地日程(可选第四接口):路径 A 不经 sidecar 时,段边界上要提交的 {global: value}。
    (现:openmm-ES bias.scheduled_values(step)。)"""

    def values(self, step: int) -> dict:
        raise NotImplementedError


class LocalTables:
    """本地表方法(可选,2026-12-15;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 2 条):不经 sidecar、在 MD
    进程里更新的表(如本地 MetaD 的山丘网格)。方法代码属于使用者(RUNTIME_DESIGN §7.3),runner 只管提交、版本和续跑:
      tables(step, cv) -> {表名: 节点值 ndarray}:边界 step 上、读完 CV 之后调用,返回要提交的表(空 = 不变);
                          runner 用 CommitTarget.set_table 提交,版本 +1,新表管 (step, step + n]。
      state() -> dict:方法状态(ndarray 可放在任意层的 dict 里),随 checkpoint 存(数组进 tables_<step>.npz);
      load(state):续跑时恢复。
    CommitTarget 要有 tables(当前各表的值)与 set_table;续跑时 runner 把 checkpoint 里的表重新 set_table(表不在
    OpenMM checkpoint 里)。"""

    def tables(self, step: int, cv: list) -> dict:
        raise NotImplementedError

    def state(self) -> dict:
        raise NotImplementedError

    def load(self, state: dict) -> None:
        raise NotImplementedError


@dataclass
class MethodSpec:
    """MD 侧 runner 需要知道的方法声明,由方法提供(替掉 runner 里写死的方法代码,§3 表)。

    name               方法名,必须等于 worker 配置 `sidecar.method`。
    lag                0:边界 b 提交,管 (b, b+n];1:先 step(1) 再在 b+1 提交(PLUMED 沉积时序,D1)。
    modes              允许的 timing.mode;只用 strict 的方法给 ("strict",)。
    update_stride_rule update_stride 校验(n, update_stride) -> None,违例自己 raise
                       (现:MetaD 要求 pace == n * stride 写死在 runner 里)。
    boundary_check     边界检查(s, step) -> None,违例自己 raise(现:MetaD 的 check_inside;
                       异常继承 MethodError 且带自己的 code,worker/MD 据此停跑而不是重启)。
    version_summary    版本日志里表的摘要 r -> {表名: summary} | None(现:rec["tables"] = {metad.name: …})。
    """

    name: str
    lag: int = 0
    modes: tuple = ("strict", "async")
    update_stride_rule: Callable | None = None
    boundary_check: Callable | None = None
    version_summary: Callable | None = None


class MethodError(Exception):
    """方法侧异常基类(worker 不再引用具体方法的异常类型)。`code` 决定 esc.v2 的 ERROR code:
    默认 "INTERNAL"(sidecar 崩溃,MD 端重启它);方法自身要终止作业的错误(如 CV 出网格)设自己的
    code(如 "CV_OUTSIDE_GRID"):MD 停跑而不是重启,重放也会一样失败(docs/protocol.md §3)。
    """

    code = "INTERNAL"


def load_entry(spec: str):
    """"module:attr" 入口点(worker 的 sidecar.method_factory)。"""
    import importlib
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f'entry {spec!r} must be "module:attr"')
    return getattr(importlib.import_module(module), attr)
