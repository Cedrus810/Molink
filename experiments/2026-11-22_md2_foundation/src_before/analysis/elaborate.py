"""Elaborate + Contract/单位检查(06 §2.0/§2.1;SS-3/SS-4/SS-5/SS-7)。

输入:过 P0+P1 的 StepSpec dict(frontends 零诊断)。
输出:StepIR 骨架(buffers + operators;边未建)。

落位规则(2026-11-12 施工定稿,RFC §7.1 中步形式):
- 携带输入:positions@t, velocities@t, forces@t(上一 step 尾部产物)。
- 用户力类算子统一落位到力块:读 positions@t+1、写 forces@t+1(atomic_add)
  + 各自 energy_partial_op<k>@t+1(reduce)+ record buffer(如有)。view 的
  epoch 由落位统一重写;id/name/params/相对顺序保持(I6)。
- observer 保持声明落位(读 positions@t)+ record buffer。
- 力块 = elaborated force_zero(writes forces@t+1)+ 落位后的用户力算子;
  V0 无独立 vv_f 算子。
- 边界归约 energy_reduce 读全部 energy partial → energy_total@t+1。
- 算子表 list 序(固定):vv_v_half, vv_x, force_zero, 用户力算子(表序),
  vv_v_half2, 用户 observer(表序), energy_reduce, kinetic_energy(2026-11-13 加)。
- id 序(06 §0):用户算子按 spec 表序编号,elaborated 接尾按插入序;
  Kahn tie-break 用 list 序。
"""
from __future__ import annotations

from ..api import operators_registry as reg
from ..ir import buffers as bufs
from ..ir import nodes
from ..ir.step_ir import add_pass, new_step_ir


def elaborate(spec):
    ir = new_step_ir(spec["run_identity"]["run_id"])
    n = int(spec["system"]["n_particles"])
    ops = []

    def add_user(name, type_, kind, params, domain, inputs, outputs, effects,
                 accumulation, energy_scratch=None):
        node = nodes.make_operator(None, name, type_, kind, False,
                                   params, domain, inputs, outputs, effects,
                                   accumulation, energy_scratch)
        ops.append(node)
        return node

    def add_elab(name, type_, kind, params, domain, inputs, outputs, effects,
                 accumulation):
        node = nodes.make_operator(None, name, type_, kind, True,
                                   params, domain, inputs, outputs, effects,
                                   accumulation)
        ops.append(node)
        return node

    # ① 状态 buffer 目录(+ 半步实例)
    ir["buffers"] += [
        bufs.make_buffer_spec("positions", "float64", [n, 3], "nm", "runtime",
                              bufs.MEMORY_DEVICE, bufs.LIFETIME_PERSISTENT),
        bufs.make_buffer_spec("velocities", "float64", [n, 3], "nm/ps", "runtime",
                              bufs.MEMORY_DEVICE, bufs.LIFETIME_PERSISTENT),
        bufs.make_buffer_spec("forces", "float64", [n, 3], "kJ/mol/nm", "runtime",
                              bufs.MEMORY_DEVICE, bufs.LIFETIME_PERSISTENT),
        bufs.make_buffer_spec("box", "float64", [3], "nm", "runtime",
                              bufs.MEMORY_DEVICE, bufs.LIFETIME_PERSISTENT),
        bufs.make_buffer_spec("velocities_half", "float64", [n, 3], "nm/ps",
                              "runtime", bufs.MEMORY_DEVICE,
                              bufs.LIFETIME_TEMPORARY),
    ]

    # ② vv_v_half、vv_x(elaborated)
    add_elab("vv_v_half", "vv_v_half", reg.KIND_INTEGRATE, {}, "PerParticle",
             [nodes.make_view(bufs.instance("velocities", "t"), "read"),
              nodes.make_view(bufs.instance("forces", "t"), "read")],
             [nodes.make_view(bufs.instance("velocities_half", "t"), "write")],
             ("Read", "Write"), None)
    add_elab("vv_x", "vv_x", reg.KIND_INTEGRATE, {}, "PerParticle",
             [nodes.make_view(bufs.instance("positions", "t"), "read"),
              nodes.make_view(bufs.instance("velocities_half", "t"), "read")],
             [nodes.make_view(bufs.instance("positions", "t+1"), "write")],
             ("Read", "Write"), None)

    # ③ force_zero(writes forces@t+1;SS-4)
    add_elab("force_zero", "force_zero", reg.KIND_FORCE, {}, "Global",
             [], [nodes.make_view(bufs.instance("forces", "t+1"), "zero")],
             ("Zero",), None)

    # ④ 用户算子按表序:力类落位 t+1;observer 保持 t
    partial_idx = 0
    partial_names = []
    for uop in spec["operators"]:
        entry = reg.OPERATORS[uop["type"]]
        if entry["kind"] == reg.KIND_FORCE:
            scratch = f"energy_partial_op{partial_idx}"
            partial_names.append(scratch)
            inputs = [nodes.make_view(bufs.instance("positions", "t+1"), "read")]
            outputs = [nodes.make_view(bufs.instance("forces", "t+1"), "atomic_add"),
                       nodes.make_view(bufs.instance(scratch, "t+1"), "reduce")]
            records = []
            for rec_name, rec_unit in entry["records"]:
                rec_buf = f"{rec_name}.{uop['name']}"
                records.append(nodes.make_view(bufs.instance(rec_buf, "t+1"), "write"))
                ir["buffers"].append(bufs.make_buffer_spec(
                    rec_buf, "float64", [1], rec_unit, f"operator:{uop['name']}",
                    bufs.MEMORY_HOST_VISIBLE, bufs.LIFETIME_HOST_VISIBLE))
            add_user(uop["name"], uop["type"], entry["kind"], uop["params"],
                     entry["domain"], inputs, outputs + records,
                     entry["effects"], entry["accumulation"],
                     energy_scratch=scratch)
            ir["buffers"].append(bufs.make_buffer_spec(
                scratch, "float64", [1], "kJ/mol", f"operator:{uop['name']}",
                bufs.MEMORY_DEVICE, bufs.LIFETIME_TEMPORARY))
            partial_idx += 1
        else:  # observer:保持声明落位(t)
            inputs = [nodes.make_view(bufs.instance("positions", "t"), "read")]
            outputs = []
            for rec_name, rec_unit in entry["records"]:
                rec_buf = f"{rec_name}.{uop['name']}"
                outputs.append(nodes.make_view(bufs.instance(rec_buf, "t"), "write"))
                ir["buffers"].append(bufs.make_buffer_spec(
                    rec_buf, "float64", [1], rec_unit, f"operator:{uop['name']}",
                    bufs.MEMORY_HOST_VISIBLE, bufs.LIFETIME_HOST_VISIBLE))
            add_user(uop["name"], uop["type"], entry["kind"], uop["params"],
                     entry["domain"], inputs, outputs, entry["effects"],
                     entry["accumulation"])

    # ⑤ vv_v_half2(elaborated)
    add_elab("vv_v_half2", "vv_v_half2", reg.KIND_INTEGRATE, {}, "PerParticle",
             [nodes.make_view(bufs.instance("velocities_half", "t"), "read"),
              nodes.make_view(bufs.instance("forces", "t+1"), "read")],
             [nodes.make_view(bufs.instance("velocities", "t+1"), "write")],
             ("Read", "Write"), None)

    # ⑥ 边界归约 energy_reduce(读全部 partial → energy_total@t+1;SS-5)
    add_elab("energy_reduce", "energy_reduce", reg.KIND_OBSERVER, {}, "Global",
             [nodes.make_view(bufs.instance(p, "t+1"), "read") for p in partial_names],
             [nodes.make_view(bufs.instance("energy_total", "t+1"), "write")],
             ("Read", "Reduce"), "split_reduce")
    ir["buffers"].append(bufs.make_buffer_spec(
        "energy_total", "float64", [1], "kJ/mol", "runtime",
        bufs.MEMORY_HOST_VISIBLE, bufs.LIFETIME_HOST_VISIBLE))

    # ⑦ 动能观测 kinetic_energy(读 velocities@t+1 → kinetic_energy@t+1;
    # 与 energy_total@t+1 同一时刻,供 NVE 总能量;用户 2026-11-13 决定加进 IR)
    add_elab("kinetic_energy", "kinetic_energy", reg.KIND_OBSERVER, {}, "Global",
             [nodes.make_view(bufs.instance("velocities", "t+1"), "read")],
             [nodes.make_view(bufs.instance("kinetic_energy", "t+1"), "write")],
             ("Read", "Reduce"), None)
    ir["buffers"].append(bufs.make_buffer_spec(
        "kinetic_energy", "float64", [1], "kJ/mol", "runtime",
        bufs.MEMORY_HOST_VISIBLE, bufs.LIFETIME_HOST_VISIBLE))

    # id 编号(06 §0):用户算子按 spec 表序,elaborated 接尾按插入序;
    # list 序(①–⑥)与 id 序不同,Kahn tie-break 用 list 序。
    user_ids = {uop["name"]: f"op-{k:04d}" for k, uop in enumerate(spec["operators"])}
    elab_seq = len(user_ids)
    for node in ops:
        if node["elaborated"]:
            node["id"] = f"op-{elab_seq:04d}"
            elab_seq += 1
        else:
            node["id"] = user_ids[node["name"]]

    ir["operators"] = ops
    add_pass(ir, "elaborate")
    return ir


def contract_check(ir, spec):
    """L0 前置检查(06 §2.1):buffer 单位/精度与 contract 一致。

    spec 已过 P 层(P105/P110);本 pass 对 elaborate 产物做内部一致性
    复查——防线性质,失败即内部 bug,raise 而非诊断。
    """
    if spec["contract"]["units"] != reg.UNITS_ALLOWED:
        raise ValueError(f"contract.units 非 V0 唯一允许集:{spec['contract']['units']!r}")
    if spec["contract"]["precision"]["policy"] != "float64":
        raise ValueError("V0 执行轨道精度恒 float64(02 §5.1)")
    for b in ir["buffers"]:
        if b["dtype"] != "float64":
            raise ValueError(f"buffer {b['name']} dtype 非 float64:{b['dtype']!r}")
        if b["memory_space"] not in (bufs.MEMORY_DEVICE, bufs.MEMORY_HOST_VISIBLE):
            raise ValueError(f"buffer {b['name']} memory_space 非法:{b['memory_space']!r}")
    add_pass(ir, "contract_check")
    return ir
