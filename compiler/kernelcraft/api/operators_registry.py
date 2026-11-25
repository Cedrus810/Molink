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
        fusion=dict(batch=False, elementwise=False, global_boundary=True), bindable=(), cost=None, oracle=None, shared_terms=None,
    ),
    "vv_v_half": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("velocities", "t"), ("forces", "t")),
        outputs=(("velocities_half", "t", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
        fusion=dict(batch=False, elementwise=True, global_boundary=False), bindable=(), cost=None, oracle=None, shared_terms=None,
    ),
    "vv_x": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("positions", "t"), ("velocities_half", "t")),
        outputs=(("positions", "t+1", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
        fusion=dict(batch=False, elementwise=True, global_boundary=False), bindable=(), cost=None, oracle=None, shared_terms=None,
    ),
    "vv_v_half2": dict(
        kind=KIND_INTEGRATE, domain="PerParticle", elaborated_only=True,
        params={},
        inputs=(("velocities_half", "t"), ("forces", "t+1")),
        outputs=(("velocities", "t+1", "write"),),
        effects=("Read", "Write"), accumulation=None, records=(), cutoff_box=False,
        fusion=dict(batch=False, elementwise=True, global_boundary=False), bindable=(), cost=None, oracle=None, shared_terms=None,
    ),
    "energy_reduce": dict(
        # 边界归约:step 末宿主端按算子表序求和 energy_partial_op<k>(SS-5)。
        # inputs 动态(部分数随 spec 而定),elaborate 填充;P112 拦截手写。
        kind=KIND_OBSERVER, domain="Global", elaborated_only=True,
        params={}, inputs=None, outputs=(("energy_total", "t+1", "write"),),
        effects=("Read", "Reduce"), accumulation="split_reduce",
        records=(("energy_total", "kJ/mol"),), cutoff_box=False,
        fusion=dict(batch=False, elementwise=False, global_boundary=True), bindable=(), cost=None, oracle=None, shared_terms=None,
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
        fusion=dict(batch=False, elementwise=False, global_boundary=True), bindable=(), cost=None, oracle=None, shared_terms=None,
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
        fusion=dict(batch=False, elementwise=False, global_boundary=False), bindable=(), cost=None, oracle="builtin", shared_terms=None,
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
        fusion=dict(batch=False, elementwise=False, global_boundary=False), bindable=(), cost=None, oracle="builtin", shared_terms=None,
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
        fusion=dict(batch=True, elementwise=False, global_boundary=False), bindable=("k", "d0"),
        cost=dict(family="distance", size="one"), oracle="builtin", shared_terms="builtin",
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
        # 先求 C 再施力:需要全局中间量,不进 chain(FL-2);batch 由模板内部分段处理
        fusion=dict(batch=True, elementwise=False, global_boundary=True), bindable=("r0", "k", "c0"),
        cost=dict(family="contact", size="pair_count"), oracle="builtin", shared_terms="builtin",
    ),
    "cv_torsion_bias": dict(
        # M-D 第二段(2026-11-23,用户:"molink 做"二面角 + cos / sin"示范")。openmm-ES physics_contract §1 torsion
        # ((−π, π],PLUMED TORSION 符号)与 §1.6 trig:func none:s = φ,d = wrap(s − at);cos / sin:s = c·f(n(φ − x0)),
        # d = s − at;U = ½k·d²(§2 harmonic)。record 单位记 dimensionless(φ 是弧度,SI 里无量纲;cos / sin 本身无量纲)。
        kind=KIND_FORCE, domain="PerBond", elaborated_only=False,
        params={
            "atoms": ("table", None),                                   # 4 个原子(P108 查个数与互异)
            "func": ("str", lambda v: v in ("none", "cos", "sin")),
            "n": ("int", lambda v: v >= 1),                             # 周期参数须为整数(contract §1.6)
            "x0": ("float", None),                                      # rad
            "c": ("float", lambda v: v != 0),
            "k": ("float", lambda v: v > 0),                            # kJ/mol/(s 的单位)²
            "at": ("float", None),                                      # 偏置中心(s 的单位)
        },
        inputs=(("positions", "t"),),
        outputs=(("forces", "t", "atomic_add"),),
        effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic",
        records=(("cv_value", "dimensionless"),), cutoff_box=False,
        fusion=dict(batch=True, elementwise=False, global_boundary=False), bindable=("k", "at"),
        cost=dict(family="torsion", size="one"), oracle="builtin", shared_terms="builtin",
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
        fusion=dict(batch=False, elementwise=False, global_boundary=True), bindable=(), cost=None, oracle="builtin", shared_terms="builtin",
    ),
}

ELABORATED_ONLY_TYPES = frozenset(
    t for t, e in OPERATORS.items() if e["elaborated_only"]
)

# ---------------------------------------------------------------------------
# 统一入口(M-D 第二段 D1,docs/PLAN_2026-11-22_MD2_FOUNDATION.md):融合 / 成本 / 力区域导出
# 只读下面这些派生函数,不再各自写类型名。
#   fusion:   batch(同 type、相互独立的实例可水平合并,F2/F3)、elementwise(可进纵向 chain,F1/F4)、
#             global_boundary(全局归约或需要全局中间量:不进 chain,FL-2)
#   bindable: 可绑定 Context 全局参数的参数名(setParameter 下一次力评估生效);参数在发射记录里的位置是
#             后端布局,见 backends/cuda/binding_table.DBL_LAYOUT
#   cost:     成本模型族 {"family": 标定 kernel 族, "size": 规模量};None = 不参与成本选择
#   oracle:   "builtin"(operators/oracle.evaluate 内建分支)、可调用对象(register_operator 注册的)或 None
#   shared_terms: 共享项声明(D3,analysis/cse.py):"builtin"(cse.BUILTIN)、可调用对象 terms(params, ctx) →
#             [(kind, key), …] 或 None(不声明,不参与共享项报告)
# ---------------------------------------------------------------------------

EFFECTS_ALLOWED = frozenset({"Read", "Write", "Zero", "AtomicAdd", "Reduce", "MutateState",
                             "ReadRNG", "UpdateRNG", "HostCallback", "ExternalSync"})  # RFC §1.2
# 黑盒(D2,RFC §1.2:"一个没有声明 effect 的 plugin 在默认模式下视为 opaque + synchronization boundary,
# 不能靠猜测融合"):登记时不给 effects 或只给 ("Opaque",)。不进任何融合组,融合组不得跨过它(FL-5)。
OPAQUE = "Opaque"
def _ir_domains():
    from ..ir.nodes import DOMAINS  # IR 层是 domain 的唯一定义(make_operator 据此拒绝)
    return frozenset(DOMAINS)


DOMAINS_ALLOWED = _ir_domains()
PARAM_TAGS = frozenset({"float", "int", "table", "str"})
REQUIRED_FIELDS = ("kind", "domain", "params", "inputs", "outputs", "accumulation", "records",
                   "cutoff_box")  # effects 不给 = 黑盒(D2)


def _types(pred):
    return frozenset(t for t, e in OPERATORS.items() if pred(e))


def batch_types():
    """可水平合并(batch)的 type。"""
    return _types(lambda e: e["fusion"]["batch"])


def elementwise_types():
    """可进纵向 chain 的逐元素 type。"""
    return _types(lambda e: e["fusion"]["elementwise"])


def global_boundary_types():
    """全局归约边界(FL-2)。"""
    return _types(lambda e: e["fusion"]["global_boundary"])


def opaque_types():
    """黑盒算子(effects = ("Opaque",))。"""
    return _types(lambda e: OPAQUE in e["effects"])


def is_opaque(op_type):
    return OPAQUE in OPERATORS[op_type]["effects"]


def force_block_types():
    """力块:kind = force_provider(含 force_zero)。"""
    return _types(lambda e: e["kind"] == KIND_FORCE)


def entry(op_type):
    return OPERATORS[op_type]


def _fail(op_type, msg):
    raise ValueError(f"register_operator({op_type!r}): {msg}")


def register_operator(op_type, desc):
    """登记一个用户 spec 可写的新算子。desc 必须给出 REQUIRED_FIELDS(单位记录、接线都由它唯一给出,同内建算子);
    effects 给出 RFC §1.2 的效应;不给或只给 ("Opaque",) 就登记为黑盒(D2):不融合、是全局边界、不参与成本选择,
    只允许 force_provider(observer 必须声明只读,Verifier R-09)。
    可选 fusion / bindable / cost / oracle(缺省:不融合、不可绑定、不参与成本选择)。
    用户算子必须带 oracle(可调用:oracle(params, positions, box=None, bonds=(), base_dir=None) → 与
    operators.oracle.evaluate 同结构的 dict)。只做登记时的字段检查,不拦运行。返回登记后的条目。"""
    global ELABORATED_ONLY_TYPES
    if not isinstance(op_type, str) or not op_type:
        _fail(op_type, "type 名必须是非空字符串")
    if op_type in OPERATORS:
        _fail(op_type, "已存在(不允许覆盖已登记的算子)")
    missing = [k for k in REQUIRED_FIELDS if k not in desc]
    if missing:
        _fail(op_type, f"缺字段 {missing}")
    e = dict(desc)
    if e["kind"] not in (KIND_FORCE, KIND_OBSERVER):
        _fail(op_type, f"kind 必须是 {KIND_FORCE} 或 {KIND_OBSERVER},实际 {e['kind']!r}")
    if e["domain"] not in DOMAINS_ALLOWED:
        _fail(op_type, f"domain {e['domain']!r} 不在 {sorted(DOMAINS_ALLOWED)} 内")
    eff = tuple(e.get("effects") or (OPAQUE,))
    opaque = OPAQUE in eff
    if opaque:
        if eff != (OPAQUE,):
            _fail(op_type, f"{OPAQUE} 不能和其他效应同时声明,实际 {list(eff)}")
        if e["kind"] != KIND_FORCE:
            _fail(op_type, "黑盒(未声明效应)只允许 force_provider;observer 必须声明效应(只读,Verifier R-09)")
        for k in ("fusion", "cost"):
            if e.get(k):
                _fail(op_type, f"黑盒(未声明效应)不能声明 {k}:不参与融合与成本选择")
        e["fusion"] = dict(batch=False, elementwise=False, global_boundary=True)
    else:
        bad = sorted(set(eff) - EFFECTS_ALLOWED)
        if bad:
            _fail(op_type, f"effects 必须是 {sorted(EFFECTS_ALLOWED)} 的非空子集(不给 = 黑盒),不认识 {bad}")
    e["effects"] = eff
    for pname, spec in e["params"].items():
        if not (isinstance(spec, tuple) and len(spec) == 2 and spec[0] in PARAM_TAGS):
            _fail(op_type, f"参数 {pname!r} 的类型标记必须是 (tag ∈ {sorted(PARAM_TAGS)}, pred|None)")
    fz = dict(batch=False, elementwise=False, global_boundary=False)
    fz.update(e.get("fusion") or {})
    if set(fz) != {"batch", "elementwise", "global_boundary"}:
        _fail(op_type, f"fusion 只认 batch / elementwise / global_boundary,实际 {sorted(fz)}")
    e["fusion"] = fz
    e["bindable"] = tuple(e.get("bindable", ()))
    for b in e["bindable"]:
        if b not in e["params"] or e["params"][b][0] != "float":
            _fail(op_type, f"bindable 参数 {b!r} 必须是本算子的 float 参数")
    e["cost"] = e.get("cost")
    if fz["batch"] and not (isinstance(e["cost"], dict) and {"family", "size"} <= set(e["cost"])):
        _fail(op_type, "fusion.batch = True 时必须给 cost = {family, size}(成本模型据此在融合与否之间选)")
    e["shared_terms"] = e.get("shared_terms")
    if e["shared_terms"] is not None and not callable(e["shared_terms"]):
        _fail(op_type, "shared_terms 必须是可调用对象 terms(params, ctx) → [(kind, key), …] 或不给")
    if not callable(e.get("oracle")):
        _fail(op_type, "用户算子必须带可调用的 oracle(参照实现,验证用)")
    e["elaborated_only"] = False
    OPERATORS[op_type] = e
    ELABORATED_ONLY_TYPES = frozenset(t for t, x in OPERATORS.items() if x["elaborated_only"])
    return e


def unregister_operator(op_type):
    """撤销 register_operator 登记的算子(测试用);内建算子不可撤销。"""
    e = OPERATORS.get(op_type)
    if e is None or e.get("oracle") == "builtin" or e["elaborated_only"]:
        raise ValueError(f"unregister_operator({op_type!r}): 不是 register_operator 登记的算子")
    del OPERATORS[op_type]
