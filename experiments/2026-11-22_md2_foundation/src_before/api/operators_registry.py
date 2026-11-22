"""内建算子注册表(05 §3;SS-2)。

效应、单位、accumulation、合法 view 接线由此**唯一给出**;step spec 只写
type/params/epoch 接线,写错即 KC-P115(frontends.validate)。02 §3 的
"效应必填"由本表结构保证:用户无从漏写,写错即拒。

params 类型标记(值级检查在 frontends.validate):
  "float" — JSON number(不含 bool),带 pred(value)->bool
  "int"   — JSON integer(不含 bool),带 pred
  "table" — {"indices": [int, ...]} 或 {"indices_file": 相对路径}
  "str"   — 非空字符串

view 模板:inputs 为 (buffer, epoch);outputs 为 (buffer, epoch, mode),
mode ∈ write|zero|atomic_add。record 输出(cv_value/rmsd/energy_total)由
前端 elaboration 生成(05 §2),不出现在用户 spec。

elaborated_only=True 的 type:仅前端生成(SS-3/SS-4),用户 spec 出现即
KC-P112。
"""
from __future__ import annotations

KIND_FORCE = "force_provider"
KIND_OBSERVER = "observer"
KIND_INTEGRATE = "integrate"  # 仅前端生成;积分器不是模块,无契约 kind 对应(02 §3)

# V0 推导目录内的全部 buffer 名(06 §1.1);spec 引用目录外名字即 KC-P114。
BUFFER_UNIVERSE = ("positions", "velocities", "forces", "box")

# 计划携带输入(05 §2):读之合法、无需 spec 内产生方;forces 的携带合法性
# 由 R-06 在 Verifier/批次 2 溯源。
CARRIED_IN = frozenset({("positions", "t"), ("forces", "t")})

# 05 §1 contract.units 的唯一允许值(02 §5:绝不混用)。
UNITS_ALLOWED = {"length": "nm", "energy": "kJ/mol", "time": "ps"}

OPERATORS = {
    # ---- 仅前端生成(elaborated)----
    # 注(2026-11-12 施工定稿,06 §2.0):V0 无独立 vv_f 算子——力评估段 =
    # force_zero + 用户力类算子落位(06 §2.0 ③④);force_zero 落位写
    # forces@t+1(generic 计划;boot step 0 的 forces@0 由执行器前置)。
    "force_zero": dict(
        kind=KIND_FORCE, domain="Global", elaborated_only=True,
        params={}, inputs=(), outputs=(("forces", "t+1", "zero"),),
        effects=("Zero",), accumulation=None, records=(), cutoff_box=False,
    ),
    "vv_v_half": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("velocities", "t"), ("forces", "t")),
        outputs=(("velocities_half", "t", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
    ),
    "vv_x": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("positions", "t"), ("velocities_half", "t")),
        outputs=(("positions", "t+1", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
    ),
    "vv_v_half2": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("velocities_half", "t"), ("forces", "t+1")),
        outputs=(("velocities", "t+1", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
    ),
    "energy_reduce": dict(
        # 边界归约:step 末宿主端按算子表序求和 energy_partial_op<k>(SS-5)。
        # inputs 动态(部分数随 spec 而定),elaborate 填充;P112 拦截手写。
        kind=KIND_OBSERVER, domain="Global", elaborated_only=True,
        params={}, inputs=None, outputs=(("energy_total", "t+1", "write"),),
        effects=("Read", "Reduce"), accumulation="split_reduce",
        records=(("energy_total", "kJ/mol"),), cutoff_box=False,
    ),
    "kinetic_energy": dict(
        # 边界观测:K = ½ Σ m_i |v_i|²,读 velocities@t+1(与 energy_total@t+1 同一时刻,
        # VV 整步速度)。质量与 vv 段一样由 kernel 隐式读取。用户 2026-11-13:
        # "可以 加进IR 看看"(为 NVE 总能量 H = K + U)。单位 u·(nm/ps)² = kJ/mol。
        kind=KIND_OBSERVER, domain="Global", elaborated_only=True,
        params={}, inputs=(("velocities", "t+1"),),
        outputs=(("kinetic_energy", "t+1", "write"),),
        effects=("Read", "Reduce"), accumulation=None,
        records=(("kinetic_energy", "kJ/mol"),), cutoff_box=False,
    ),

    # ---- 用户 spec 可写 ----
    "harmonic_bond": dict(
        kind=KIND_FORCE, domain="PerBond", elaborated_only=False,
        params={
            "k": ("float", lambda v: v > 0),    # kJ/mol/nm^2
            "r0": ("float", lambda v: v > 0),   # nm
        },
        inputs=(("positions", "t"),),
        outputs=(("forces", "t", "atomic_add"),),
        effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic",
        records=(), cutoff_box=False,
    ),
    "lj_cutoff": dict(
        kind=KIND_FORCE, domain="PerPair", elaborated_only=False,
        params={
            "epsilon": ("float", lambda v: v > 0),  # kJ/mol
            "sigma": ("float", lambda v: v > 0),    # nm
            "cutoff": ("float", lambda v: v > 0),   # nm
        },
        inputs=(("positions", "t"),),
        outputs=(("forces", "t", "atomic_add"),),
        effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic",
        records=(), cutoff_box=True,
    ),
    "cv_distance_bias": dict(
        kind=KIND_FORCE, domain="PerPair", elaborated_only=False,
        params={
            "i": ("int", lambda v: v >= 0),
            "j": ("int", lambda v: v >= 0),
            "k": ("float", lambda v: v > 0),    # kJ/mol/nm^2
            "d0": ("float", lambda v: v > 0),   # nm
        },
        inputs=(("positions", "t"),),
        outputs=(("forces", "t", "atomic_add"),),
        effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic",
        records=(("cv_value", "nm"),), cutoff_box=False,
    ),
    "cv_contact_bias": dict(
        kind=KIND_FORCE, domain="PerPair", elaborated_only=False,
        params={
            "group_a": ("table", None),
            "group_b": ("table", None),
            "r0": ("float", lambda v: v > 0),   # nm
            "p": ("int", lambda v: v >= 2 and v % 2 == 0),
            "k": ("float", lambda v: v > 0),
            "c0": ("float", lambda v: v >= 0),
        },
        inputs=(("positions", "t"),),
        outputs=(("forces", "t", "atomic_add"),),
        effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic",
        # 配位数 C = Σ s(r) 无量纲(2026-11-13 验收 D6 更正,原误标 nm)
        records=(("cv_value", "dimensionless"),), cutoff_box=False,
    ),
    "rmsd_observer": dict(
        # 全局归约边界;V0 观测不施 bias(04 §4 C3)。
        kind=KIND_OBSERVER, domain="Global", elaborated_only=False,
        params={
            "group": ("table", None),
            "ref_file": ("str", None),
        },
        inputs=(("positions", "t"),),
        outputs=(),
        effects=("Read", "Reduce"), accumulation=None,
        records=(("rmsd", "nm"),), cutoff_box=False,
    ),
}

ELABORATED_ONLY_TYPES = frozenset(
    t for t, e in OPERATORS.items() if e["elaborated_only"]
)
