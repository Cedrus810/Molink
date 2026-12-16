"""构建期:JAX 写的 MLP -> 固定形状 StableHLO(+ CPU float32 参照),供 jaxc 编成 .pjrt,由 sdk/modules/jax_mlp 执行。

docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1。由 sdk/examples/jax_dpa4/export_dpa4.py 抽出与模型无关的部分,
按边形式逐运算保持原顺序(DPA4 改走本工具后 HLO 应不变)。

模型适配器:`--model module:attr` 指向 load(config: dict, symbols: list[str]) -> model,model 有:
  rcut_nm                 按边形式必需:截断(nm)
  type_index(symbols)     元素 -> 模型的类型下标;不认识的元素抛 ValueError(写出元素名)
  globals                 可选:全局参数名列表(对应 MOLINKForce.addGlobalParameter,顺序即 g 的顺序);
  globals_default         可选:默认值列表
  name                    可选:写进 meta 的模型名
  两种形式二选一(都有时取按边):
  edge_energy(src, dst, vec_nm, mask, g) -> 标量 kJ/mol   按边形式:无序对展开成两条有向边,src = 邻居、dst = 中心,
      vec_nm = x[src] − x[dst](最小镜像,nm),mask 标出有效边;g 是 float64[G],没有全局参数时为 None。
      空槽的 vec_nm 由本工具填成 (2·rcut, 0, 0)(适配器声明 handles_padding = True 时由适配器自己处理)。
  energy(pos_nm, box, g) -> 标量 kJ/mol                     基本形式(对应 TorchForce 的 forward(positions, box)):
      pos_nm float64[N,3](未折回)、box float64[3,3](行是盒矢量)、g 同上。邻居由模型自己处理。
力 = −∂E/∂x 由本工具用 jax.value_and_grad 求,模型不用管。

导出函数(全部固定形状;方括号里的输入只在 G > 0 时有):
  按边  (pos f32[N,3], pairs i32[C,2], counts i32[3] = (起点, 对数, 绑定容量), box f64[3,3], [globals f64[G]],
         forces_in f32[N,3]→0, energy_in f64[1]→1, flag_in i32[1]→2) -> (forces, energy, flag)
  基本  (pos f32[N,3], box f64[3,3], [globals f64[G]], forces_in, energy_in, flag_in) -> (forces, energy, flag)
  flag(按边)= 候选对数 > C 或截断内对数 > C2(粘滞;对数 > 绑定容量时 OpenMM 会整次重算,那一次不算);基本形式原样传回。
  共享边(--shared-edges,2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §8):边表由同一 MOLINKForce 里的生产者模块
        (sdk/modules/edge_builder)从邻居表挑出、压实后经共享缓冲给出,几个模型共用,各自不再筛候选对:
        (pos f32[N,3], edges i32[E,2] = 截断内的无序对 (i, j), ecount i32[2] = (边数, 溢出标记), box f64[3,3], [globals f64[G]],
         forces_in, energy_in, flag_in) -> (forces, energy, flag);E = --pair-capacity;能量函数与按边压实路径相同;
        flag = max(flag_in, ecount[1])。
  共享边向量(--shared-vec,2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §10):边向量 vec = x_j − x_i 也由 edge_builder 给出,
        模型只对 vec 求导,梯度经共享缓冲交给 edge_builder 的反向实例汇总成力:
        (edges i32[E,2], ecount i32[2], vec f64[E,3], [globals f64[G]], forces_in, energy_in, flag_in, gvec_in f64[E,3])
        -> (forces = 0, energy, flag, gvec = ∂E/∂vec);能量函数同按边路径的 edges()。
用法:
  python -m molink.jaxmlp.export --model molink.jaxmlp.models.dpa4:load --model-config cfg.json
         (--symbols O,H,H,... | --cfg cfg.npz --case cubic) [--periodic] [--capacity C [--pair-capacity C2]] --out DIR
         [--eval-pos a.npy,b.npy --eval-tags a,b --eval-box box.npy] [--matmul-precision highest]
产物:model.mlir、compile_options.pb、meta.json、(--eval-pos 时)cpu_ref_<tag>.npz。

--custom-call-lib cueq(docs/DESIGN_2026-12-03_CUEQ_ROUTE_B.md §5.2):模型里有 cuEquivariance `uniform_1d`(CUDA)时用。
  要在 GPU 机器、装了 cuequivariance 的环境里跑;没设 JAX_PLATFORMS 时本工具设成 "cuda,cpu"(lower 走 CUDA)。
  lower 期间记录 compile_uniform_1d_ctypes 的参数与 handle -> cueq_plans.txt(+ .json);只放行 uniform_1d_cuda,
  其余 custom_call 照旧退出;meta.format = molink.jaxmlp/2(多 custom_calls / preload / cueq_plans / handle_mode)。
  jaxc 第 5 个参数给 cueq_plans.txt;PJRT 插件用导出环境里的 xla_cuda_plugin.so。
  运行(MD 进程)与 jaxc 都设 CUEQUIVARIANCE_OPS_U1D_ALGOS=4(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)。
  --eval-pos 参照:适配器提供 reference_adapter()(同一模型、不含 custom_call,如 method="naive")时用它在 CPU 上算;
  没有就退出(参照不能用被测的 cueq 路径自己算)。
  不给 --custom-call-lib 时行为与原来完全相同。
"""
import argparse
import importlib
import json
import os
import sys
import time

_USER_JAX_PLATFORMS = os.environ.get("JAX_PLATFORMS")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

FORMAT = "molink.jaxmlp/1"
FORMAT_CUSTOM_CALL = "molink.jaxmlp/2"
CUSTOM_CALL_LIBS = ("cueq",)
_TAIL = "forces f32[N,3]->{0}, energy f64[1]->{1}, flag i32[1]->{2}"


def signature(form, n_glob):
    """meta 的 signature 字段;运行期模块按 (form, G > 0) 核对。按边、G = 0 时与旧 jax_dpa4 逐字相同。"""
    if form == "shared_vec":
        head = "edges i32[E,2], ecount i32[2], vec f64[E,3], "
        if n_glob:
            head += "globals f64[G], "
        return head + _TAIL.format(0, 1, 2) + ", gvec f64[E,3]->3"
    if form == "edges":
        head = "pos f32[N,3], pairs i32[C,2], counts i32[3], box f64[3,3], "
    elif form == "shared_edges":
        head = "pos f32[N,3], edges i32[E,2], ecount i32[2], box f64[3,3], "
    elif form == "positions":
        head = "pos f32[N,3], box f64[3,3], "
    else:
        raise ValueError(f"form must be 'edges', 'shared_edges' or 'positions', got {form!r}")
    if n_glob:
        head += "globals f64[G], "
    return head + _TAIL.format(0, 1, 2)


def inv3(m, jnp):
    a, b, c = m[0], m[1], m[2]
    r0, r1, r2 = jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)
    return jnp.stack([r0, r1, r2], axis=1) / jnp.dot(a, r0)


def form_of(model):
    if hasattr(model, "edge_energy"):
        return "edges"
    if hasattr(model, "energy"):
        return "positions"
    raise ValueError("model adapter has neither edge_energy(src, dst, vec_nm, mask, g) nor energy(pos_nm, box, g)")


def make_fn(model, n, cap, periodic, cap2=None, n_glob=0, shared=False, vec_in=False):
    """按边形式。cap = 候选对容量(neighbor_pairs 的前 cap 对);cap2 = 截断内对的容量(给了才压实,模型只算 2·cap2 条边)。
    shared = True:共享边形式(边表由生产者模块给出,cap 不用,cap2 = E;2026-12-16)。"""
    import jax
    import jax.numpy as jnp
    compact = cap2 is not None
    rcut_nm = float(model.rcut_nm)
    pad = not getattr(model, "handles_padding", False)

    def min_image(d, box):
        if periodic:
            f = d @ inv3(box, jnp)
            d = (f - jnp.round(f)) @ box
        return d

    def edges(i, j, m, d, g):
        """d = 邻居 j − 中心 i(最小镜像,nm)。调用方算 d,与旧 export_dpa4.py 一样每条路径只算一次(HLO 逐字相同)。"""
        src = jnp.concatenate([j, i]).astype(jnp.int64)
        dst = jnp.concatenate([i, j]).astype(jnp.int64)
        mask = jnp.concatenate([m, m])
        vec = jnp.concatenate([d, -d])
        if pad:  # 空槽填 (2·rcut, 0, 0):模型不会碰到 r = 0
            vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rcut_nm, 0.0, 0.0]))
        return model.edge_energy(src, dst, vec, mask, g)

    def select(pos, pairs, counts, box):
        """在 cap 个候选对里挑出 r < rcut 的对,压实到 cap2 个槽(不求导)。返回 (ci, cj, cmask, 有效对数)。"""
        pos = jax.lax.stop_gradient(pos)
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        k = jnp.cumsum(m.astype(jnp.int32)) - 1
        tgt = jnp.where(m, k, cap2)  # 无效对与超出 cap2 的对都落到越界位置,被 drop
        ci = jnp.zeros(cap2, jnp.int32).at[tgt].set(i, mode="drop")
        cj = jnp.zeros(cap2, jnp.int32).at[tgt].set(j, mode="drop")
        nvalid = jnp.sum(m.astype(jnp.int32))
        cmask = jnp.arange(cap2, dtype=jnp.int32) < nvalid
        return ci, cj, cmask & (ci != cj), nvalid

    def energy(pos, ci, cj, cmask, box, g):
        d = min_image((pos[cj] - pos[ci]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        return edges(ci, cj, cmask, d, g)

    def energy_direct(pos, pairs, counts, box, g):
        """不压实:全部 cap 个候选对都进图,掩码掉无效的。"""
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        return edges(i, j, m, d, g)

    def body(pos, pairs, counts, box, g, flag_in):
        over = (counts[1] > cap) & (counts[1] <= counts[2])  # 候选对超过 cap(OpenMM 自己扩容重算的那次不算)
        if compact:
            ci, cj, cmask, nvalid = select(pos, pairs, counts, box)
            e, grad = jax.value_and_grad(energy)(pos, ci, cj, cmask, box, g)
            over = over | ((nvalid > cap2) & (counts[1] <= counts[2]))  # 截断内对超过 cap2
        else:
            e, grad = jax.value_and_grad(energy_direct)(pos, pairs, counts, box, g)
        return ((-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                jnp.maximum(flag_in, over.astype(jnp.int32)))

    if vec_in:  # 共享边向量(§10):能量只是 vec 的函数,对 vec 求导;力由 edge_builder 的反向实例汇总
        def body_vec(edg, ecount, vec, g, flag_in):
            ci = jnp.clip(edg[:, 0], 0, n - 1)
            cj = jnp.clip(edg[:, 1], 0, n - 1)
            cmask = (jnp.arange(cap2, dtype=jnp.int32) < jnp.minimum(ecount[0], cap2)) & (ci != cj)
            e, gv = jax.value_and_grad(lambda v: edges(ci, cj, cmask, v, g))(vec)
            return (jnp.zeros((n, 3), jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                    jnp.maximum(flag_in, (ecount[1] > 0).astype(jnp.int32)), gv.astype(jnp.float64))

        if n_glob:
            def fn(edges_in, ecount, vec, globals_in, forces_in, energy_in, flag_in, gvec_in):
                return body_vec(edges_in, ecount, vec, globals_in, flag_in)
        else:
            def fn(edges_in, ecount, vec, forces_in, energy_in, flag_in, gvec_in):
                return body_vec(edges_in, ecount, vec, None, flag_in)
        spec = [jax.ShapeDtypeStruct((cap2, 2), jnp.int32), jax.ShapeDtypeStruct((2,), jnp.int32),
                jax.ShapeDtypeStruct((cap2, 3), jnp.float64)]
        if n_glob:
            spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
        spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
                 jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((cap2, 3), jnp.float64)]
        return fn, tuple(spec)

    if shared:  # 共享边:edges / ecount 来自生产者模块(压实顺序同 select:候选对的原顺序)
        def body_shared(pos, edg, ecount, box, g, flag_in):
            ci = jnp.clip(edg[:, 0], 0, n - 1)
            cj = jnp.clip(edg[:, 1], 0, n - 1)
            cmask = (jnp.arange(cap2, dtype=jnp.int32) < jnp.minimum(ecount[0], cap2)) & (ci != cj)
            e, grad = jax.value_and_grad(energy)(pos, ci, cj, cmask, box, g)
            return ((-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                    jnp.maximum(flag_in, (ecount[1] > 0).astype(jnp.int32)))

        if n_glob:
            def fn(pos, edges_in, ecount, box, globals_in, forces_in, energy_in, flag_in):
                return body_shared(pos, edges_in, ecount, box, globals_in, flag_in)
        else:
            def fn(pos, edges_in, ecount, box, forces_in, energy_in, flag_in):
                return body_shared(pos, edges_in, ecount, box, None, flag_in)
        spec = [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((cap2, 2), jnp.int32),
                jax.ShapeDtypeStruct((2,), jnp.int32), jax.ShapeDtypeStruct((3, 3), jnp.float64)]
        if n_glob:
            spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
        spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
                 jax.ShapeDtypeStruct((1,), jnp.int32)]
        return fn, tuple(spec)

    # 参数名会写进 MLIR(jax.arg_info):无全局参数时与旧 export_dpa4.py 的 fn 同名,HLO 才能逐字相同
    if n_glob:
        def fn(pos, pairs, counts, box, globals_in, forces_in, energy_in, flag_in):
            return body(pos, pairs, counts, box, globals_in, flag_in)
    else:
        def fn(pos, pairs, counts, box, forces_in, energy_in, flag_in):
            return body(pos, pairs, counts, box, None, flag_in)

    spec = [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32), jax.ShapeDtypeStruct((3, 3), jnp.float64)]
    if n_glob:
        spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
    spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
             jax.ShapeDtypeStruct((1,), jnp.int32)]
    return fn, tuple(spec)


def make_fn_positions(model, n, n_glob=0):
    """基本形式:E(pos, box, g),邻居由模型自己处理。"""
    import jax
    import jax.numpy as jnp

    def energy(pos, box, g):
        return model.energy(pos.astype(jnp.float64), box, g)

    def body(pos, box, g, flag_in):
        e, grad = jax.value_and_grad(energy)(pos, box, g)
        return (-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64), flag_in

    if n_glob:
        def fn(pos, box, globals_in, forces_in, energy_in, flag_in):
            return body(pos, box, globals_in, flag_in)
    else:
        def fn(pos, box, forces_in, energy_in, flag_in):
            return body(pos, box, None, flag_in)

    spec = [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((3, 3), jnp.float64)]
    if n_glob:
        spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
    spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
             jax.ShapeDtypeStruct((1,), jnp.int32)]
    return fn, tuple(spec)


def brute_pairs(pos, box, rcut_nm):
    """暴力找 r < rcut 的无序对(参照与测试用)。box 为 None 时不做最小镜像。"""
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


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def load_adapter(spec, config, symbols):
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ValueError(f"--model must be 'module:attr', got {spec!r}")
    mod, attr = spec.split(":")
    return getattr(importlib.import_module(mod), attr)(config, symbols)


def main(argv=None):
    ap = argparse.ArgumentParser(description="export a JAX MLP for the molink jax_mlp module")
    ap.add_argument("--model", required=True, help="adapter loader, module:attr")
    ap.add_argument("--model-config", default=None, help="JSON file passed to the loader")
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--capacity", type=int, default=None, help="edges form: candidate pair capacity")
    ap.add_argument("--pair-capacity", type=int, default=None,
                    help="edges form: compact pairs within the cutoff into this many slots (default: no compaction)")
    ap.add_argument("--shared-edges", action="store_true",
                    help="shared_edges form: the edge list comes from an edge_builder module through shared buffers "
                         "(needs --pair-capacity; docs/MODULE_DATAFLOW_DESIGN.md §8)")
    ap.add_argument("--shared-vec", action="store_true",
                    help="shared_vec form: edge list and edge vectors from edge_builder, the model returns dE/dvec "
                         "(needs --pair-capacity; docs/MODULE_DATAFLOW_DESIGN.md §10)")
    ap.add_argument("--matmul-precision", default="highest",
                    help="jax default_matmul_precision at lowering; 'highest' = full fp32 dots (no TF32 on Ampere+)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-pos", default=None, help="comma list of .npy positions (nm) for CPU float32 references")
    ap.add_argument("--eval-box", default=None, help=".npy box (nm) for the periodic case")
    ap.add_argument("--eval-tags", default=None, help="comma list of tags -> cpu_ref_<tag>.npz")
    ap.add_argument("--custom-call-lib", action="append", choices=CUSTOM_CALL_LIBS, default=[],
                    help="allow custom calls from this library (cueq: cuEquivariance uniform_1d; needs a GPU)")
    a = ap.parse_args(argv)
    use_cueq = "cueq" in a.custom_call_lib
    if use_cueq and _USER_JAX_PLATFORMS is None and "jax" not in sys.modules:
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    os.makedirs(a.out, exist_ok=True)
    if a.cfg:
        c = np.load(a.cfg)
        sym = [str(s) for s in c[f"{a.case}/sym"]]
        periodic = bool(c[f"{a.case}/periodic"])
    else:
        sym = a.symbols.split(",")
        periodic = a.periodic
    n = len(sym)
    config = json.load(open(a.model_config)) if a.model_config else {}

    import jax
    jax.config.update("jax_enable_x64", True)
    from jax._src.lib import xla_client

    if use_cueq and jax.default_backend() != "gpu":
        raise SystemExit(f"export: --custom-call-lib cueq lowers on CUDA, but the default JAX backend is "
                         f"{jax.default_backend()!r} (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}); "
                         "run on a GPU machine with JAX_PLATFORMS=cuda,cpu")
    t0 = time.time()
    model = load_adapter(a.model, config, sym)
    form = form_of(model)
    model.type_index(sym)  # 不认识的元素在这里报错
    gnames = list(getattr(model, "globals", []) or [])
    gdef = [float(x) for x in (getattr(model, "globals_default", None) or [0.0] * len(gnames))]
    if len(gdef) != len(gnames):
        raise SystemExit(f"export: globals_default has {len(gdef)} values for {len(gnames)} globals")
    ng = len(gnames)
    if a.shared_vec:
        if form != "edges" or not a.pair_capacity:
            raise SystemExit("export: --shared-vec needs an edge_energy model and --pair-capacity")
        form = "shared_vec"
        fn, spec = make_fn(model, n, None, periodic, a.pair_capacity, ng, vec_in=True)
        donate = tuple(range(3 + ng, 7 + ng))
    elif a.shared_edges:
        if form != "edges" or not a.pair_capacity:
            raise SystemExit("export: --shared-edges needs an edge_energy model and --pair-capacity")
        form = "shared_edges"
        fn, spec = make_fn(model, n, None, periodic, a.pair_capacity, ng, shared=True)
        donate = tuple(range(4 + ng, 7 + ng))
    elif form == "edges":
        if a.capacity is None:
            raise SystemExit("export: edges form needs --capacity")
        fn, spec = make_fn(model, n, a.capacity, periodic, a.pair_capacity, ng)
        donate = tuple(range(4 + ng, 7 + ng))
    else:
        fn, spec = make_fn_positions(model, n, ng)
        donate = tuple(range(2 + ng, 5 + ng))
    t1 = time.time()
    plans = None
    if use_cueq:
        from molink.jaxmlp import cueq
        with cueq.record() as plans, jax.default_matmul_precision(a.matmul_precision):
            low = jax.jit(fn, donate_argnums=donate, keep_unused=True).lower(*spec)
    else:
        with jax.default_matmul_precision(a.matmul_precision):
            low = jax.jit(fn, donate_argnums=donate, keep_unused=True).lower(*spec)
    text = low.as_text()
    nalias = text.count("tf.aliasing_output")
    if nalias != len(donate):
        raise SystemExit(f"export: expected {len(donate)} aliased inputs, got {nalias}")
    if not use_cueq and "custom_call" in text:
        raise SystemExit("export: lowered module contains custom_call (PJRT plugin alone may not provide it)")
    if use_cueq:
        calls = cueq.custom_calls(text)
        other = sorted({t for t, _h in calls if t != cueq.TARGET})
        if other:
            raise SystemExit(f"export: custom_call target(s) {other} are not provided by --custom-call-lib cueq")
        if not plans:
            raise SystemExit("export: --custom-call-lib cueq given but lowering made no uniform_1d plan")
        in_hlo = {h for _t, h in calls}
        recorded = {p["handle_at_export"] for p in plans}
        if in_hlo != recorded:  # HLO 里的 handle 不是本次记录的 plan 给的 -> 运行期回放会缺 plan
            raise SystemExit(f"export: uniform_1d_cuda handles in HLO {sorted(in_hlo, key=str)} != recorded {sorted(recorded)}")
    with open(os.path.join(a.out, "model.mlir"), "w") as fh:
        fh.write(text)
    opts = xla_client.CompileOptions()
    opts.executable_build_options.num_replicas = 1
    opts.executable_build_options.num_partitions = 1
    with open(os.path.join(a.out, "compile_options.pb"), "wb") as fh:
        fh.write(opts.SerializeAsString())
    meta = {"format": FORMAT_CUSTOM_CALL if use_cueq else FORMAT, "form": form, "model": getattr(model, "name", a.model), "model_adapter": a.model,
            "model_config": config, "n_atoms": n, "periodic": periodic,
            "symbols": ",".join(sym), "globals": gnames, "globals_default": gdef,
            "matmul_precision": a.matmul_precision, "jax": jax.__version__, "units": "nm, kJ/mol",
            "signature": signature(form, ng), "arch": None}
    if form == "edges":
        meta.update({"rcut_nm": float(model.rcut_nm), "capacity": a.capacity,
                     "pair_capacity": a.pair_capacity if a.pair_capacity else a.capacity,
                     "compact": bool(a.pair_capacity)})
    elif form in ("shared_edges", "shared_vec"):
        meta.update({"rcut_nm": float(model.rcut_nm), "pair_capacity": a.pair_capacity})
    if use_cueq:
        preload, ops_jax = cueq.library_paths()
        cueq.write_plans(os.path.join(a.out, cueq.PLANS_FILE), preload, ops_jax, plans)
        with open(os.path.join(a.out, cueq.PLANS_FILE[:-4] + ".json"), "w") as fh:
            json.dump({"preload": preload, "ops_jax": ops_jax, "plans": plans}, fh, indent=1)
        meta.update({"custom_calls": [{"target": cueq.TARGET, "api_version": 1, "symbol": cueq.SYMBOL,
                                       "library": ops_jax}],
                     "preload": preload, "cueq_plans": cueq.PLANS_FILE, "cueq_plan_count": len(plans),
                     "cueq_handles": [p["handle_at_export"] for p in plans], "handle_mode": "stable",
                     "versions": cueq.versions()})
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"exported {form} N={n} C={a.capacity} C2={a.pair_capacity} G={ng} precision={a.matmul_precision} "
          f"periodic={periodic}: {len(text)} bytes, load {t1 - t0:.1f}s, lower {time.time() - t1:.1f}s", flush=True)

    tags = a.eval_tags.split(",") if a.eval_tags else []
    if use_cueq and a.eval_pos:
        if not hasattr(model, "reference_adapter"):
            raise SystemExit("export: --eval-pos with --custom-call-lib cueq needs model.reference_adapter() "
                             "(same model without custom calls) for the CPU reference")
        ref_model = model.reference_adapter()
        if form == "edges":
            fn, _ = make_fn(ref_model, n, a.capacity, periodic, a.pair_capacity, ng)
        elif form == "shared_edges":
            fn, _ = make_fn(ref_model, n, None, periodic, a.pair_capacity, ng, shared=True)
        elif form == "shared_vec":
            fn, _ = make_fn(ref_model, n, None, periodic, a.pair_capacity, ng, vec_in=True)
        else:
            fn, _ = make_fn_positions(ref_model, n, ng)
        eval_device = jax.devices("cpu")[0]
    else:
        eval_device = None
    for k, pos_path in enumerate(a.eval_pos.split(",") if a.eval_pos else []):
        tag = tags[k] if k < len(tags) else str(k)
        pos = np.load(pos_path).astype(np.float64)
        box = np.load(a.eval_box) if a.eval_box else None
        b = np.asarray(box if box is not None else np.eye(3), np.float64)
        gl = [np.asarray(gdef, np.float64)] if ng else []
        tail = [np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32)]
        npairs = None
        if form == "edges":
            pairs = brute_pairs(pos, box if periodic else None, float(model.rcut_nm))
            if len(pairs) > a.capacity:
                raise SystemExit(f"eval: {len(pairs)} pairs > capacity {a.capacity}")
            buf = np.zeros((a.capacity, 2), np.int32)
            buf[:len(pairs)] = pairs
            counts = np.array([0, len(pairs), a.capacity], np.int32)
            args = [pos.astype(np.float32), buf, counts, b] + gl + tail
            npairs = len(pairs)
        elif form == "shared_edges":
            pairs = brute_pairs(pos, box if periodic else None, float(model.rcut_nm))
            buf = np.zeros((a.pair_capacity, 2), np.int32)
            k = min(len(pairs), a.pair_capacity)
            buf[:k] = pairs[:k]
            args = [pos.astype(np.float32), buf, np.array([k, int(len(pairs) > a.pair_capacity)], np.int32), b] + gl + tail
            npairs = len(pairs)
        elif form == "shared_vec":  # 参照:按导出函数的约定在 CPU 上算 vec(float32 坐标相减后转 double,最小镜像),力 = 汇总梯度
            pairs = brute_pairs(pos, box if periodic else None, float(model.rcut_nm))
            k = min(len(pairs), a.pair_capacity)
            buf = np.zeros((a.pair_capacity, 2), np.int32)
            buf[:k] = pairs[:k]
            p32 = pos.astype(np.float32)
            d = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(np.float64)
            if periodic:
                f = d @ np.linalg.inv(b)
                d = (f - np.round(f)) @ b
            d[k:] = 0.0
            args = [buf, np.array([k, int(len(pairs) > a.pair_capacity)], np.int32), d] + gl + tail + \
                [np.zeros((a.pair_capacity, 3))]
            npairs = len(pairs)
        else:
            args = [pos.astype(np.float32), b] + gl + tail
        with jax.default_matmul_precision(a.matmul_precision), \
                (jax.default_device(eval_device) if eval_device is not None else _nullcontext()):
            outs = jax.jit(fn)(*args)
        f, e, flag = outs[0], outs[1], outs[2]
        if form == "shared_vec":  # 力 = 反向汇总:F_i += g, F_j -= g
            gv = np.asarray(outs[3])
            f = np.zeros((n, 3))
            np.add.at(f, buf[:k, 0], gv[:k])
            np.add.at(f, buf[:k, 1], -gv[:k])
        np.savez(os.path.join(a.out, f"cpu_ref_{tag}.npz"), E=float(np.asarray(e)[0]), F=np.asarray(f, np.float64),
                 pairs=-1 if npairs is None else npairs)
        print(f"cpu float32 reference [{tag}]: E={float(np.asarray(e)[0]):.6f} kJ/mol, pairs {npairs}, "
              f"flag={int(np.asarray(flag)[0])}", flush=True)


if __name__ == "__main__":
    main()
