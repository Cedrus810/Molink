"""DPA4-Mini 经 deepmd JAX 后端导出固定形状 StableHLO 的可行性检查（CPU，只读使用 openmm_dpa4c）。

docs/JAX_MLP_DESIGN.md §4 第 3 步前置；用户 2026-11-19："你 想要拼成 jax 推理版本还是 怎么搞 都可以"。

做法：deepmd 的图接口 call_common_lower_graph(atype, n_node, edge_index, edge_vec, edge_mask, charge_spin)。
  - 边向量在函数里由坐标算（nm → Å，周期体系最小镜像），边按固定容量补齐 + 掩码（对应 abi.module 的 neighbor_pairs）；
  - 能量 eV → kJ/mol；力 = −∂E/∂pos（pos 单位 nm，直接得 kJ/mol/nm）。
检查：
  1. 导出能否成功（platforms=["cuda"]，形状全固定）；StableHLO 里有哪些 custom_call；
  2. CPU 上算的 E/F 与 experiments/2026-10-19_phaseA_checks/ref.npz（deepmd Python，.pt2 t0）比；
     参照噪声：该实验 README 的"rep"（插件重复计算之差，cubic max|dF| 4.7e-3 kJ/mol/nm）。
  3. 补齐的假边（mask=0）不改变结果。
用法: python -I probe_export.py --out <dir> [--cases edge_in,cubic]
"""
import argparse
import json
import os
import re
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

CKPT = "/home/ruigengji/MLP/DPA4/DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt"
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
EV_TO_KJ = 96.48533212331002


def load_cfg(path):
    c = np.load(path)
    tags = sorted({k.split("/")[0] for k in c.files})
    return {t: ([str(s) for s in c[f"{t}/sym"]], c[f"{t}/pos"],
                c[f"{t}/box"] if bool(c[f"{t}/periodic"]) else None) for t in tags}


def min_image(d, box):
    if box is None:
        return d
    inv = np.linalg.inv(box)
    f = d @ inv
    f -= np.round(f)
    return f @ box


def build_edges(pos_nm, box_nm, rcut_nm):
    """有向边 [src=邻居, dst=中心]，所有 |d| < rcut 的有序对。"""
    n = len(pos_nm)
    src, dst = [], []
    for i in range(n):
        d = min_image(pos_nm - pos_nm[i], box_nm)
        r = np.linalg.norm(d, axis=1)
        js = np.nonzero((r < rcut_nm) & (np.arange(n) != i))[0]
        src.extend(js.tolist())
        dst.extend([i] * len(js))
    return np.array([src, dst], dtype=np.int64)


def to_jax_params(obj, jnp, seen=None):
    """把 dpmodel 对象树里的 numpy 数组换成 jax 数组（deepmd.jax 用 flax 做的同一件事）。返回换掉的个数。"""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = 0
    if isinstance(obj, dict):
        items = list(obj.items())
        for k, v in items:
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
                obj[k] = jnp.asarray(v)
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
        return n
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
                obj[i] = jnp.asarray(v)
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
        return n
    if isinstance(obj, tuple):
        for v in obj:
            n += to_jax_params(v, jnp, seen)
        return n
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("deepmd"):
        for k, v in list(vars(obj).items()):
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
                setattr(obj, k, jnp.asarray(v))
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
    return n


def inv3(m):
    """3x3 矩阵的解析逆（伴随矩阵 / 行列式），只用逐元素运算。"""
    import jax.numpy as jnp
    a, b, c = m[0], m[1], m[2]
    r0 = jnp.cross(b, c)
    r1 = jnp.cross(c, a)
    r2 = jnp.cross(a, b)
    det = jnp.dot(a, r0)
    return jnp.stack([r0, r1, r2], axis=1) / det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="edge_in,edge_out,cubic")
    ap.add_argument("--pad", type=int, default=64, help="extra masked edges")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    # dpmodel/array_api.py 的 sigmoid 对 jax 数组会 `from deepmd.jax.env import jax`，而 deepmd.jax.env 要 flax。
    # 只在本进程放一个替身模块（不改环境）：它只提供 jax / jnp。
    import sys
    import types
    _env = types.ModuleType("deepmd.jax.env")
    _env.jax, _env.jnp = jax, jnp
    sys.modules["deepmd.jax.env"] = _env
    # dpmodel/model/edge_transform_output.py 调 frame_id_from_n_node(n_node) 时没传静态 n_total，
    # 函数里 int(sum(n_node)) 在 jit 下不行（函数文档要求 export 时传静态值）。本进程内包一层，补上当前构型的原子数。
    import deepmd.dpmodel.utils.neighbor_graph.graph as _graph
    _orig_fid = _graph.frame_id_from_n_node
    STATIC_N = [None]

    def _fid(n_node, n_total=None):
        return _orig_fid(n_node, STATIC_N[0] if n_total is None else n_total)

    _graph.frame_id_from_n_node = _fid
    from deepmd.pt.utils.serialization import serialize_from_file
    # dpmodel（array-api）实现，不经 deepmd.jax（它要 flax，openmm_dpa4c 里没有，生产环境不装）。
    # checkpoint 的模型类型写作 "SeZM"（只有 pt_expt 注册了这个别名），dpmodel 里对应 DPA4EnergyModel。
    from deepmd.dpmodel.model.dpa4_model import DPA4EnergyModel as BaseModel

    t0 = time.time()
    data = serialize_from_file(CKPT)
    # pt checkpoint 的 dict 先按 pt_expt 的规则转成 dpmodel 能收的 atomic dict（纯 dict 操作）
    from deepmd.pt_expt.model.dpa4_model import DPA4EnergyModel as PtExptDPA4
    md = data["model"]
    if str(md.get("type", "")).lower() in ("sezm", "dpa4"):
        md = PtExptDPA4._unwrap_pt_sezm_model(md)
    if str(md.get("type", "")).lower() == "sezm_atomic":
        md = PtExptDPA4._normalize_pt_sezm_atomic(md)
    model = BaseModel.deserialize(md)
    import deepmd.dpmodel.model.edge_transform_output  # noqa: F401  确保已加载，再统一替换
    for _m in list(sys.modules.values()):
        if getattr(_m, "__name__", "").startswith("deepmd") and getattr(_m, "frame_id_from_n_node", None) is _orig_fid:
            _m.frame_id_from_n_node = _fid
    n_conv = to_jax_params(model, jnp)
    print(f"converted {n_conv} numpy parameter arrays to jax arrays", flush=True)
    type_map = list(model.get_type_map())
    rcut_A = float(model.get_rcut())
    print(f"model loaded {time.time() - t0:.1f}s; rcut {rcut_A} A; ntypes {len(type_map)}; "
          f"dim_fparam {model.get_dim_fparam()}; jax {jax.__version__}", flush=True)

    cfg = load_cfg(os.path.join(PHASEA, "cfg.npz"))
    ref = np.load(os.path.join(PHASEA, "ref.npz"))
    report = {"rcut_A": rcut_A, "jax": jax.__version__, "cases": {}}

    for tag in a.cases.split(","):
        sym, pos, box = cfg[tag]
        n = len(sym)
        STATIC_N[0] = n
        atype = np.array([type_map.index(s) for s in sym], dtype=np.int64)
        ei = build_edges(pos, box, rcut_A / 10.0)
        e_real = ei.shape[1]
        cap = e_real + a.pad
        ei_pad = np.zeros((2, cap), dtype=np.int64)
        ei_pad[:, :e_real] = ei
        mask = np.zeros(cap, dtype=bool)
        mask[:e_real] = True
        box_arr = np.eye(3) * 1e3 if box is None else np.asarray(box, dtype=np.float64)
        periodic = box is not None

        def model_e(pos_nm, edge_index, edge_mask, box_nm):
            d = pos_nm[edge_index[0]] - pos_nm[edge_index[1]]  # 邻居 − 中心
            d = d.astype(jnp.float64)
            if periodic:
                inv = inv3(box_nm)  # 解析 3x3 逆；jnp.linalg.inv 在 GPU 上会引入 cusolver custom call
                f = d @ inv
                d = (f - jnp.round(f)) @ box_nm
            vec = jnp.where(edge_mask[:, None], d * 10.0, jnp.array([2.0 * rcut_A, 0.0, 0.0]))
            out = model.call_common_lower_graph(
                jnp.asarray(atype), jnp.array([n], dtype=jnp.int64), edge_index, vec,
                edge_mask, charge_spin=jnp.array([[0.0, 1.0]]))
            return jnp.sum(out["energy_redu"]) * EV_TO_KJ

        def energy_forces(pos_nm, edge_index, edge_mask, box_nm):
            e, g = jax.value_and_grad(model_e)(pos_nm, edge_index, edge_mask, box_nm)
            return e, -g

        rec = {"n_atoms": n, "edges": e_real, "capacity": cap, "periodic": periodic}
        for pdt in ("float64", "float32"):
            t1 = time.time()
            spec = (jax.ShapeDtypeStruct((n, 3), jnp.dtype(pdt)),
                    jax.ShapeDtypeStruct((2, cap), jnp.int64),
                    jax.ShapeDtypeStruct((cap,), jnp.bool_),
                    jax.ShapeDtypeStruct((3, 3), jnp.float64))
            try:
                exp = jax.export.export(jax.jit(energy_forces), platforms=["cuda"])(*spec)
                text = exp.mlir_module()
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                rec[f"export_{pdt}"] = f"FAILED: {type(exc).__name__}: {exc}"[:2000]
                print(f"[{tag}] export {pdt} FAILED: {exc}", flush=True)
                continue
            path = os.path.join(a.out, f"{tag}_{pdt}.mlir")
            with open(path, "w") as fh:
                fh.write(text)
            targets = sorted(set(re.findall(r"stablehlo\.custom_call @([\w.$-]+)", text)) |
                             set(re.findall(r'call_target_name = "([^"]+)"', text)))
            dyn = "?x" in text or "tensor<?" in text
            rec[f"export_{pdt}"] = {"seconds": round(time.time() - t1, 1), "bytes": len(text),
                                    "custom_calls": targets, "dynamic_shapes": dyn}
            print(f"[{tag}] export {pdt}: {len(text)} bytes, {time.time() - t1:.1f}s, custom_calls={targets}, "
                  f"dynamic={dyn}", flush=True)

            # CPU 求值，与参照比
            f = jax.jit(energy_forces)
            x = pos.astype(pdt)
            t2 = time.time()
            e, F = f(x, ei_pad, mask, box_arr)
            e = float(e)
            F = np.asarray(F, dtype=np.float64)
            dt = time.time() - t2
            e2, F2 = f(x, ei[:, :], np.ones(e_real, bool), box_arr) if a.pad else (e, F)
            de = abs(e - float(ref[f"{tag}/E"]))
            dF = float(np.max(np.abs(F - ref[f"{tag}/F"])))
            pad_dF = float(np.max(np.abs(np.asarray(F2) - F)))
            rec[f"eval_{pdt}"] = {"E": e, "E_ref": float(ref[f"{tag}/E"]), "dE": de, "max_dF": dF,
                                  "max_F_ref": float(np.max(np.abs(ref[f"{tag}/F"]))),
                                  "pad_vs_nopad_max_dF": pad_dF, "pad_vs_nopad_dE": abs(float(e2) - e),
                                  "cpu_first_call_s": round(dt, 1)}
            print(f"[{tag}] eval {pdt}: E={e:.6f} ref={float(ref[f'{tag}/E']):.6f} |dE|={de:.3g} "
                  f"max|dF|={dF:.3g} (max|F| {np.max(np.abs(ref[f'{tag}/F'])):.3g}); pad vs no-pad "
                  f"|dE|={abs(float(e2) - e):.3g} max|dF|={pad_dF:.3g}", flush=True)
        report["cases"][tag] = rec
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
