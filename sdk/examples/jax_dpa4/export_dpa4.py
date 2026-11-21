"""构建期：DPA4（deepmd dpmodel 实现）→ 固定形状 StableHLO，供 jaxc 编成 .pjrt，由 jax_dpa4 模块在 abi.module 里执行。

docs/JAX_MLP_DESIGN.md §4.4、第 3 步；可行性见 experiments/2026-11-19_dpa4_jax_export/RESULTS.md。
在有 deepmd 的环境里运行（openmm_dpa4c，只运行、不装包），JAX_PLATFORMS=cpu 即可。

导出的函数（全部固定形状；N、类型、容量 C、是否周期在导出时定死）:
  (pos f32[N,3] nm,                 # abi.module 的 positions（system 序、未折回）
   pairs i32[C,2],                  # neighbor_pairs 的前 C 对（模块拷到自己的定长缓冲）
   counts i32[3],                   # (起点, 本次对数, 本次绑定容量)
   box f64[3,3] nm,                 # 周期体系的盒矢量（行），非周期时忽略
   forces_in f32[N,3]  donate→0, energy_in f64[1] donate→1, flag_in i32[1] donate→2)
  -> (forces f32[N,3] kJ/mol/nm, energy f64[1] kJ/mol, flag i32[1])
  先在 C 个候选对里挑出 r < rcut 的对，压实到 C2（--pair-capacity）个槽（cumsum + scatter，不求导），DPA4 只算这 2·C2 条边；
  flag = max(flag_in, (对数 > C 或 截断内对数 > C2) 且 对数 ≤ 绑定容量)：粘滞的溢出标记（对数 > 绑定容量时 OpenMM 会整次重算，那一次不算）。
  无序对 (i, j) 在图里展开成两条有向边 [src=邻居, dst=中心]；charge/spin 固定。

为了不往生产环境装 flax，进程内绕过三处（不改环境）：
  1. 不用 deepmd.jax（要 flax），直接用 dpmodel 的 DPA4EnergyModel，参数 numpy → jax 数组；
  2. dpmodel/array_api.py 的 sigmoid 对 jax 数组会 import deepmd.jax.env → 放替身模块；
  3. edge_transform_output 调 frame_id_from_n_node 不传静态 n_total → 包一层补上 N。
用法:
  python -I export_dpa4.py --ckpt <.pt> --symbols O,H,H,... | --cfg cfg.npz --case cubic
         --capacity C [--periodic] --out DIR [--eval-pos a.npy,b.npy --eval-tags a,b --eval-box box.npy]
产物: model.mlir、compile_options.pb、meta.json、（--eval-pos 时）cpu_ref_<tag>.npz（同一函数在 CPU 上 float32 坐标的 E/F）
"""
import argparse
import json
import os
import sys
import time
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

EV_TO_KJ = 96.48533212331002


def to_jax_params(obj, jnp, seen=None):
    """dpmodel 对象树里的 numpy 参数换成 jax 数组（deepmd.jax 用 flax 做的同一件事）。返回个数。"""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = 0

    def conv(v):
        return isinstance(v, np.ndarray) and v.dtype.kind in "fiub"

    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if conv(v):
                obj[k] = jnp.asarray(v)
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if conv(v):
                obj[i] = jnp.asarray(v)
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
    elif isinstance(obj, tuple):
        for v in obj:
            n += to_jax_params(v, jnp, seen)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("deepmd"):
        for k, v in list(vars(obj).items()):
            if conv(v):
                setattr(obj, k, jnp.asarray(v))
                n += 1
            else:
                n += to_jax_params(v, jnp, seen)
    return n


def inv3(m, jnp):
    a, b, c = m[0], m[1], m[2]
    r0, r1, r2 = jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)
    return jnp.stack([r0, r1, r2], axis=1) / jnp.dot(a, r0)


def load_model(ckpt, jax, jnp, static_n):
    # 绕过 2：sigmoid 的 deepmd.jax.env
    env = types.ModuleType("deepmd.jax.env")
    env.jax, env.jnp = jax, jnp
    sys.modules["deepmd.jax.env"] = env
    from deepmd.pt.utils.serialization import serialize_from_file
    from deepmd.pt_expt.model.dpa4_model import DPA4EnergyModel as PtExptDPA4
    from deepmd.dpmodel.model.dpa4_model import DPA4EnergyModel
    import deepmd.dpmodel.model.edge_transform_output  # noqa: F401
    import deepmd.dpmodel.utils.neighbor_graph.graph as graph

    # 绕过 3：静态 n_total
    orig = graph.frame_id_from_n_node

    def fid(n_node, n_total=None):
        return orig(n_node, static_n if n_total is None else n_total)

    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("deepmd") and getattr(m, "frame_id_from_n_node", None) is orig:
            m.frame_id_from_n_node = fid

    # 绕过 1：dpmodel 实现；pt checkpoint 的 dict 按 pt_expt 的规则规整
    md = serialize_from_file(ckpt)["model"]
    if str(md.get("type", "")).lower() in ("sezm", "dpa4"):
        md = PtExptDPA4._unwrap_pt_sezm_model(md)
    if str(md.get("type", "")).lower() == "sezm_atomic":
        md = PtExptDPA4._normalize_pt_sezm_atomic(md)
    model = DPA4EnergyModel.deserialize(md)
    to_jax_params(model, jnp)
    return model


def make_fn(model, jax, jnp, atype, n, cap, periodic, charge_spin, cap2=None):
    """cap = 候选对容量（neighbor_pairs 的前 cap 对）；cap2 = 截断内对的容量（给了才压实，DPA4 只算 2·cap2 条边）。
    cap2 为 None 时走不压实的直接路径（2026-11-19 在 2080 Ti 上验过的那版）。"""
    compact = cap2 is not None
    rcut_A = float(model.get_rcut())
    rcut_nm = rcut_A / 10.0
    atype = jnp.asarray(atype, dtype=jnp.int64)
    cs = jnp.asarray([charge_spin], dtype=jnp.float64)

    def min_image(d, box):
        if periodic:
            f = d @ inv3(box, jnp)
            d = (f - jnp.round(f)) @ box
        return d

    def select(pos, pairs, counts, box):
        """在 cap 个候选对里挑出 r < rcut 的对，压实到 cap2 个槽（不求导）。返回 (ci, cj, cmask, 有效对数)。"""
        pos = jax.lax.stop_gradient(pos)
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        k = jnp.cumsum(m.astype(jnp.int32)) - 1
        tgt = jnp.where(m, k, cap2)  # 无效对与超出 cap2 的对都落到越界位置，被 drop
        ci = jnp.zeros(cap2, jnp.int32).at[tgt].set(i, mode="drop")
        cj = jnp.zeros(cap2, jnp.int32).at[tgt].set(j, mode="drop")
        nvalid = jnp.sum(m.astype(jnp.int32))
        cmask = jnp.arange(cap2, dtype=jnp.int32) < nvalid
        return ci, cj, cmask & (ci != cj), nvalid

    def energy(pos, ci, cj, cmask, box):
        d = min_image((pos[cj] - pos[ci]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        src = jnp.concatenate([cj, ci]).astype(jnp.int64)
        dst = jnp.concatenate([ci, cj]).astype(jnp.int64)
        mask = jnp.concatenate([cmask, cmask])
        vec = jnp.concatenate([d, -d]) * 10.0
        vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rcut_A, 0.0, 0.0]))
        out = model.call_common_lower_graph(atype, jnp.array([n], dtype=jnp.int64), jnp.stack([src, dst]), vec,
                                            mask, charge_spin=cs)
        return jnp.sum(out["energy_redu"]) * EV_TO_KJ

    def energy_direct(pos, pairs, counts, box):
        """不压实：全部 cap 个候选对都进图，掩码掉无效的。"""
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        src = jnp.concatenate([j, i]).astype(jnp.int64)
        dst = jnp.concatenate([i, j]).astype(jnp.int64)
        mask = jnp.concatenate([m, m])
        vec = jnp.concatenate([d, -d]) * 10.0
        vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rcut_A, 0.0, 0.0]))
        out = model.call_common_lower_graph(atype, jnp.array([n], dtype=jnp.int64), jnp.stack([src, dst]), vec,
                                            mask, charge_spin=cs)
        return jnp.sum(out["energy_redu"]) * EV_TO_KJ

    def fn(pos, pairs, counts, box, forces_in, energy_in, flag_in):
        over = (counts[1] > cap) & (counts[1] <= counts[2])  # 候选对超过 cap（OpenMM 自己扩容重算的那次不算）
        if compact:
            ci, cj, cmask, nvalid = select(pos, pairs, counts, box)
            e, g = jax.value_and_grad(energy)(pos, ci, cj, cmask, box)
            over = over | ((nvalid > cap2) & (counts[1] <= counts[2]))  # 截断内对超过 cap2
        else:
            e, g = jax.value_and_grad(energy_direct)(pos, pairs, counts, box)
        return ((-g).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                jnp.maximum(flag_in, over.astype(jnp.int32)))

    spec = (jax.ShapeDtypeStruct((n, 3), jnp.float32),
            jax.ShapeDtypeStruct((cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((3, 3), jnp.float64),
            jax.ShapeDtypeStruct((n, 3), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.float64),
            jax.ShapeDtypeStruct((1,), jnp.int32))
    return fn, spec, rcut_nm


def brute_pairs(pos, box, rcut_nm):
    n = len(pos)
    out = []
    for a in range(n):
        d = pos[a + 1:] - pos[a]
        if box is not None:
            f = d @ np.linalg.inv(box)
            d = (f - np.round(f)) @ box
        r = np.linalg.norm(d, axis=1)
        out.extend((a, a + 1 + b) for b in np.nonzero(r < rcut_nm)[0])
    return np.array(out, dtype=np.int32).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--pair-capacity", type=int, default=None,
                    help="compact pairs within the cutoff into this many slots (default: no compaction)")
    ap.add_argument("--matmul-precision", default="highest",
                    help="jax default_matmul_precision at lowering; 'highest' = full fp32 dots (no TF32 on Ampere+), "
                         "like DP_TF32_INFER=0 in deepmd's .pt2 freeze")
    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--charge-spin", default="0,1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-pos", default=None, help="comma list of .npy positions (nm) for CPU float32 references")
    ap.add_argument("--eval-box", default=None, help=".npy box (nm) for the periodic case")
    ap.add_argument("--eval-tags", default=None, help="comma list of tags -> cpu_ref_<tag>.npz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cfg:
        c = np.load(a.cfg)
        sym = [str(s) for s in c[f"{a.case}/sym"]]
        periodic = bool(c[f"{a.case}/periodic"])
    else:
        sym = a.symbols.split(",")
        periodic = a.periodic
    n = len(sym)
    cs = [float(x) for x in a.charge_spin.split(",")]

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax._src.lib import xla_client

    t0 = time.time()
    model = load_model(a.ckpt, jax, jnp, n)
    type_map = list(model.get_type_map())
    atype = [type_map.index(s) for s in sym]
    cap2 = a.pair_capacity
    fn, spec, rcut_nm = make_fn(model, jax, jnp, atype, n, a.capacity, periodic, cs, cap2)
    t1 = time.time()
    with jax.default_matmul_precision(a.matmul_precision):
        low = jax.jit(fn, donate_argnums=(4, 5, 6), keep_unused=True).lower(*spec)
    text = low.as_text()
    nalias = text.count("tf.aliasing_output")
    if nalias != 3:
        raise SystemExit(f"export: expected 3 aliased inputs, got {nalias}")
    if "custom_call" in text:
        raise SystemExit("export: lowered module contains custom_call (PJRT plugin alone may not provide it)")
    with open(os.path.join(a.out, "model.mlir"), "w") as fh:
        fh.write(text)
    opts = xla_client.CompileOptions()
    opts.executable_build_options.num_replicas = 1
    opts.executable_build_options.num_partitions = 1
    with open(os.path.join(a.out, "compile_options.pb"), "wb") as fh:
        fh.write(opts.SerializeAsString())
    meta = {"model": "DPA4", "ckpt": a.ckpt, "n_atoms": n, "capacity": a.capacity,
            "pair_capacity": cap2 if cap2 else a.capacity, "compact": bool(cap2),
            "matmul_precision": a.matmul_precision,
            "periodic": periodic,
            "rcut_nm": rcut_nm, "charge_spin": cs, "symbols": "".join(f"{s}," for s in sym).rstrip(","),
            "jax": jax.__version__, "units": "nm, kJ/mol",
            "signature": "pos f32[N,3], pairs i32[C,2], counts i32[3], box f64[3,3], forces f32[N,3]->0, "
                         "energy f64[1]->1, flag i32[1]->2"}
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"exported N={n} C={a.capacity} C2={cap2} precision={a.matmul_precision} periodic={periodic}: {len(text)} bytes, load {t1 - t0:.1f}s, "
          f"lower {time.time() - t1:.1f}s", flush=True)

    tags = a.eval_tags.split(",") if a.eval_tags else []
    for k, pos_path in enumerate(a.eval_pos.split(",") if a.eval_pos else []):
        tag = tags[k] if k < len(tags) else str(k)
        pos = np.load(pos_path).astype(np.float64)
        box = np.load(a.eval_box) if a.eval_box else None
        pairs = brute_pairs(pos, box if periodic else None, rcut_nm)
        if len(pairs) > a.capacity:
            raise SystemExit(f"eval: {len(pairs)} pairs > capacity {a.capacity}")
        buf = np.zeros((a.capacity, 2), np.int32)
        buf[:len(pairs)] = pairs
        counts = np.array([0, len(pairs), a.capacity], np.int32)
        b = np.asarray(box if box is not None else np.eye(3), np.float64)
        with jax.default_matmul_precision(a.matmul_precision):
            f, e, flag = jax.jit(fn)(pos.astype(np.float32), buf, counts, b, np.zeros((n, 3), np.float32),
                                 np.zeros(1), np.zeros(1, np.int32))
        np.savez(os.path.join(a.out, f"cpu_ref_{tag}.npz"), E=float(np.asarray(e)[0]), F=np.asarray(f, np.float64),
                 pairs=len(pairs))
        print(f"cpu float32 reference [{tag}]: E={float(np.asarray(e)[0]):.6f} kJ/mol, {len(pairs)} pairs, "
              f"flag={int(np.asarray(flag)[0])}", flush=True)


if __name__ == "__main__":
    main()
