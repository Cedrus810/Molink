"""IR 层缺陷注入器(04 §3 NT-01…NT-09;06 §6)。

部分违规(NT-03 同址、NT-09 成环)在合法 spec 中**不可表达**——注入器直接
产/改 StepIR 再跑 verify。需要保持 pass 工件新鲜的注入统一走 rebuild()
(epoch_ssa → effect_alias → dag → liveness);NT-09 只加边、不重建,
让 R-04 自己发现环。

每个注入器:(ir) -> ir(原地修改);INJECTIONS = [(id, base, expected, fn)],
base 是测试侧的合法 IR 选择器("c0"/"c1"/"rmsd")。NT-06b 是 R-07 第二
分句(split_reduce scratch 被他人读)的负向测试,04 §3 表未单列。
"""
from __future__ import annotations

from kernelcraft.analysis import dag, effect_alias, epoch_ssa, liveness
from kernelcraft.ir import edges as ir_edges

INJECTIONS = []


def injection(iid, base, expected):
    def deco(fn):
        INJECTIONS.append((iid, base, expected, fn))
        return fn
    return deco


def _rebuild(ir):
    epoch_ssa.run(ir)
    effect_alias.run(ir)
    dag.run(ir)
    liveness.run(ir)
    return ir


def _op(ir, name):
    return next(o for o in ir["operators"] if o["name"] == name)


def _view(inst, mode):
    return {"instance": inst, "mode": mode, "range": "full"}


def _sort_edges(ir):
    ir["edges"].sort(key=lambda e: (e["src"], e["dst"], e["type"],
                                    e["marker"] or "", e["instance"]))
    return ir


@injection("NT-01", "c0", {"KC-E003"})
def nt01(ir):
    """删除 force zero 节点 → R-03(力未清零)。"""
    ir["operators"] = [o for o in ir["operators"] if o["name"] != "force_zero"]
    return _rebuild(ir)


@injection("NT-02", "c0", {"KC-E006"})
def nt02(ir):
    """力块改读上一 step 坐标(复用陈旧力,坐标已更新)→ R-06。"""
    for op in ir["operators"]:
        if op["kind"] == "force_provider" and not op["elaborated"]:
            for v in op["inputs"]:
                if v["instance"] == "positions@t+1":
                    v["instance"] = "positions@t"
    return _rebuild(ir)


@injection("NT-03", "c0", {"KC-E002"})
def nt03(ir):
    """同名 buffer 两 epoch 强制同址(旧版仍被 vv_x 读)→ R-02。"""
    next(b for b in ir["buffers"] if b["name"] == "positions")["alias_policy"] = \
        "inplace_update"
    return ir


@injection("NT-03b", "rmsd", {"KC-E002"})
def nt03b(ir):
    """V1-5 liveness 版 R-02:positions 声明各 epoch 共用存储,但 positions@t 在 positions@t+1
    产生之后仍被 rmsd 观测读(且 vv_x 同节点读旧写新)→ 区间相交 → R-02。"""
    next(b for b in ir["buffers"] if b["name"] == "positions")["alias_policy"] = \
        "epochs_share_storage"
    return ir


@injection("NT-04", "rmsd", {"KC-E001"})
def nt04(ir):
    """observer 读从未写过的实例(非携带输入合法集)→ R-01。"""
    _op(ir, "rmsd")["inputs"][0]["instance"] = "positions@t+2"
    return _rebuild(ir)


@injection("NT-05", "c0", {"KC-E005"})
def nt05(ir):
    """vv_x 输入输出同址(非 elementwise)→ R-05。"""
    _op(ir, "vv_x")["inputs"][0]["instance"] = "positions@t+1"
    return _rebuild(ir)


@injection("NT-06", "c1", {"KC-E007"})
def nt06(ir):
    """lj 的力输出改写到 bond 的 split_reduce scratch(策略混用)→ R-07。"""
    _op(ir, "lj")["outputs"][0] = _view("energy_partial_op0@t+1", "atomic_add")
    return _rebuild(ir)


@injection("NT-06b", "c1", {"KC-E007"})
def nt06b(ir):
    """他人读 split_reduce scratch → R-07 第二分句。"""
    _op(ir, "lj")["inputs"].append(_view("energy_partial_op0@t+1", "read"))
    return _rebuild(ir)


@injection("NT-07", "rmsd", {"KC-E009"})
def nt07(ir):
    """observer 偷写力 → R-09(连带 R-03:forces@t 无清零)。"""
    rmsd = _op(ir, "rmsd")
    rmsd["outputs"].append(_view("forces@t", "atomic_add"))
    rmsd["effects"].append("AtomicAdd")
    return _rebuild(ir)


@injection("NT-08", "c0", {"KC-E008"})
def nt08(ir):
    """力 buffer 单位违约 → R-08。"""
    next(b for b in ir["buffers"] if b["name"] == "forces")["unit"] = "kcal/mol/nm"
    return ir


@injection("NT-09a", "c0", {"KC-E004"})
def nt09a(ir):
    """人为 RAW 回边成环:v_half2 → vv_x → bond → v_half2 → R-04。"""
    vh2 = _op(ir, "vv_v_half2")["id"]
    vx = _op(ir, "vv_x")["id"]
    ir["edges"].append(ir_edges.make_edge(vh2, vx, "RAW", "t+1", "positions@t+1"))
    return _sort_edges(ir)  # 不重建:让 R-04 自己发现环


@injection("NT-09b", "c1", {"KC-E004"})
def nt09b(ir):
    """PHYSICAL 边成环:cv_d → vv_v_half → vv_x → cv_d → R-04。"""
    cv = _op(ir, "cv_d")["id"]
    vh = _op(ir, "vv_v_half")["id"]
    ir["edges"].append(ir_edges.make_edge(cv, vh, "PHYSICAL", "t+1", "forces@t+1"))
    return _sort_edges(ir)
