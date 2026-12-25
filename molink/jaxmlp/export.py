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
  超集边表(两种共享形式加 --superset-capacity S,2026-12-22,docs/MODULE_DATAFLOW_DESIGN.md §12):生产者的 cutoff 可以比本模型的大
        (几个 cutoff 不同的模型共用一张边表)。共享输入 / gvec 的长度是 S;图里先按本模型的 cutoff 挑边、压实到 --pair-capacity
        个槽再调模型,所以模型的计算量与自己筛边时相同,边的集合与顺序也相同;gvec 在没挑中的边上为 0。
  维里与每原子能量(--quantities virial,atom_energies,2026-12-22,ABI v1):在 flag(shared_vec 时在 gvec)之后多出
        virial_in f64[9]、atom_energies_in f64[N] 两个输入,对应的输出同序。virial = ∂E/∂h(h 的行是盒矢量,分数坐标固定,
        kJ/mol/nm;要 --periodic),与力在同一次反向求导里得到:边向量加上值为 0 的形变 (d·h⁻¹)·δh,对 δh 求导,能量和力的
        计算不变;shared_vec 形式因此在 vec 之后多一个输入 box f64[3,3]。atom_energies 要适配器提供
          edge_energy_atoms(src, dst, vec_nm, mask, g) -> (E, 每原子能量 [N]),按边形式;energy_atoms(pos_nm, box, g),基本形式;
        E 与不带 _atoms 的方法相同,每原子能量之和等于 E。不给 --quantities 时导出物与以前逐字相同。
  参数导数(--quantities parameter_derivatives,2026-12-23,ABI minor 2,docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md):
        末尾多出 parameter_derivatives_in f64[G] -> ∂E/∂g(坐标与盒固定),与力在同一次反向求导里得到;模型要有 globals。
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
  另写 vendor_ops.json(molink.jaxmlp.vendor):厂商库、版本、运行时要设的环境变量;运行入口据此提示缺什么。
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


QUANTITIES = ("virial", "atom_energies", "parameter_derivatives")


def signature(form, n_glob, quantities=()):
    """meta 的 signature 字段;运行期模块按 (form, G > 0, 附加量) 核对。按边、G = 0 时与旧 jax_dpa4 逐字相同。"""
    if form == "shared_vec":
        head = "edges i32[E,2], ecount i32[2], vec f64[E,3], " + ("box f64[3,3], " if "virial" in quantities else "")
        if n_glob:
            head += "globals f64[G], "
        return head + _TAIL.format(0, 1, 2) + ", gvec f64[E,3]->3" + _extra_signature(4, quantities)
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
    return head + _TAIL.format(0, 1, 2) + _extra_signature(3, quantities)


def _extra_signature(first, quantities):
    shape = {"virial": "f64[9]", "atom_energies": "f64[N]", "parameter_derivatives": "f64[G]"}
    return "".join(f", {q} {shape[q]}->{first + k}" for k, q in enumerate(quantities))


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


def make_fn(model, n, cap, periodic, cap2=None, n_glob=0, shared=False, vec_in=False, superset=None, quantities=(), member=None, energy_only=False):
    """按边形式。cap = 候选对容量(neighbor_pairs 的前 cap 对);cap2 = 截断内对的容量(给了才压实,模型只算 2·cap2 条边)。
    shared = True:共享边形式(边表由生产者模块给出,cap 不用,cap2 = E;2026-12-16)。
    member:区域模型(molink.jaxmlp.region)的 System 原子掩码,只留两端都在区域里的对;None 时 HLO 与以前相同。
    superset = S:共享输入长 S,可含 r >= rcut 的边;先挑出本模型 cutoff 内的边压实到 cap2 个槽(2026-12-22)。
    共享形式加 member 时必须给 superset:边表里可以有别的区域的边,挑边时一并去掉(2026-12-23)。
    energy_only(与 shared 一起,不导出):返回 E(pos, edges, ecount, box, g),给 molink.jaxmlp.hessian 求二阶导数(2026-12-24)。"""
    links = getattr(model, "links", None)   # 链接原子(molink.jaxmlp.region,2026-12-23):编号接在 System 原子后面,n、n+1……
    if links is not None and vec_in:
        raise ValueError("make_fn: a region with link atoms cannot use shared edge vectors (its extra edges depend on the positions)")
    if member is not None and (shared or vec_in) and superset is None:
        raise ValueError("make_fn: a region model that reads shared edges selects its own edges: give superset")
    import jax
    import jax.numpy as jnp
    compact = cap2 is not None
    rcut_nm = float(model.rcut_nm)
    pad = not getattr(model, "handles_padding", False)
    virial, atoms, dg = "virial" in quantities, "atom_energies" in quantities, "parameter_derivatives" in quantities

    def value_and_grads(efn, x, g):
        """efn(x, δh, g) -> E 或 (E, 每原子能量)。返回 (E, ∂E/∂x, 附加输出 tuple);没有附加量时就是原来的 value_and_grad。"""
        if not quantities:
            e, gx = jax.value_and_grad(lambda y: efn(y, None, g))(x)
            return e, gx, ()
        val, (gx, gh, *gg) = jax.value_and_grad(efn, argnums=(0, 1, 2) if dg else (0, 1), has_aux=atoms)(x, jnp.zeros((3, 3)), g)
        e, ea = val if atoms else (val, None)
        return e, gx, tuple({"virial": lambda: jnp.reshape(gh, (9,)), "atom_energies": lambda: ea.astype(jnp.float64),
                             "parameter_derivatives": lambda: gg[0].astype(jnp.float64)}[q]() for q in quantities)

    def min_image(d, box):
        if periodic:
            f = d @ inv3(box, jnp)
            d = (f - jnp.round(f)) @ box
        return d

    def link_edges(pos, dh, box):
        """链接原子与区域内每个原子、链接原子之间的边:(i, j, 有效, 向量)。链接原子 = 里面的原子 + 固定距离 × 指向外面原子的单位向量,
        所以它受的力由求导分到这两个原子上。不经邻居表:这些边不多,全部列出,按截断去掉。"""
        def between(a, b):
            v = min_image((pos[b] - pos[a]).astype(jnp.float64), box)
            return v + (jax.lax.stop_gradient(v) @ inv3(box, jnp)) @ dh if virial and dh is not None else v
        u = between(links["inside"], links["outside"])
        reach = jnp.asarray(links["distance"])[:, None] * u / jnp.sqrt(jnp.sum(u * u, axis=1, keepdims=True))
        offset = jnp.concatenate([jnp.zeros((1, 3)), reach])   # 第 0 行给真实原子
        a, b = links["pairs"][:, 0], links["pairs"][:, 1]
        real, slot = np.concatenate([np.arange(n), links["inside"]]), np.concatenate([np.zeros(n, int), 1 + np.arange(len(links["inside"]))])
        v = between(real[a], real[b]) + offset[slot[b]] - offset[slot[a]]
        return a, b, jnp.sum(jax.lax.stop_gradient(v) ** 2, axis=1) < rcut_nm * rcut_nm, v

    def edges(i, j, m, d, g, dh=None, box=None, pos=None):
        """d = 邻居 j − 中心 i(最小镜像,nm)。调用方算 d,与旧 export_dpa4.py 一样每条路径只算一次(HLO 逐字相同)。
        dh:盒的形变(值为 0,只用来求 ∂E/∂h)。"""
        if virial and dh is not None:
            d = d + (jax.lax.stop_gradient(d) @ inv3(box, jnp)) @ dh
        if links is not None:
            i, j, m, d = (jnp.concatenate([x, y]) for x, y in zip((i, j, m, d), link_edges(pos, dh, box)))
        src = jnp.concatenate([j, i]).astype(jnp.int64)
        dst = jnp.concatenate([i, j]).astype(jnp.int64)
        mask = jnp.concatenate([m, m])
        vec = jnp.concatenate([d, -d])
        if pad:  # 空槽填 (2·rcut, 0, 0):模型不会碰到 r = 0
            vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rcut_nm, 0.0, 0.0]))
        if atoms and dh is not None:
            return model.edge_energy_atoms(src, dst, vec, mask, g)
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
        if member is not None:
            m = m & jnp.asarray(member)[i] & jnp.asarray(member)[j]
        k = jnp.cumsum(m.astype(jnp.int32)) - 1
        tgt = jnp.where(m, k, cap2)  # 无效对与超出 cap2 的对都落到越界位置,被 drop
        ci = jnp.zeros(cap2, jnp.int32).at[tgt].set(i, mode="drop")
        cj = jnp.zeros(cap2, jnp.int32).at[tgt].set(j, mode="drop")
        nvalid = jnp.sum(m.astype(jnp.int32))
        cmask = jnp.arange(cap2, dtype=jnp.int32) < nvalid
        return ci, cj, cmask & (ci != cj), nvalid

    def energy(pos, ci, cj, cmask, box, g, dh=None):
        d = min_image((pos[cj] - pos[ci]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        return edges(ci, cj, cmask, d, g, dh, box, pos)

    def energy_direct(pos, pairs, counts, box, g, dh=None):
        """不压实:全部 cap 个候选对都进图,掩码掉无效的。"""
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        if member is not None:
            m = m & jnp.asarray(member)[i] & jnp.asarray(member)[j]
        return edges(i, j, m, d, g, dh, box, pos)

    def body(pos, pairs, counts, box, g, flag_in):
        over = (counts[1] > cap) & (counts[1] <= counts[2])  # 候选对超过 cap(OpenMM 自己扩容重算的那次不算)
        if compact:
            ci, cj, cmask, nvalid = select(pos, pairs, counts, box)
            e, grad, extra = value_and_grads(lambda x, dh, g: energy(x, ci, cj, cmask, box, g, dh), pos, g)
            over = over | ((nvalid > cap2) & (counts[1] <= counts[2]))  # 截断内对超过 cap2
        else:
            e, grad, extra = value_and_grads(lambda x, dh, g: energy_direct(x, pairs, counts, box, g, dh), pos, g)
        return ((-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                jnp.maximum(flag_in, over.astype(jnp.int32))) + extra

    def pick(edg, ecount, d):
        """超集边表 -> (本模型用的行号 sel[cap2], 有效槽, 有效边数)。d = 每行的边向量(判定同 select:r < rcut、r > 0、i != j)。"""
        d = jax.lax.stop_gradient(d)
        r2 = jnp.sum(d * d, axis=1)
        idx = jnp.arange(superset, dtype=jnp.int32)
        m = (idx < jnp.minimum(ecount[0], superset)) & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (edg[:, 0] != edg[:, 1])
        if member is not None:
            m = m & jnp.asarray(member)[edg[:, 0]] & jnp.asarray(member)[edg[:, 1]]
        tgt = jnp.where(m, jnp.cumsum(m.astype(jnp.int32)) - 1, cap2)
        sel = jnp.zeros(cap2, jnp.int32).at[tgt].set(idx, mode="drop")
        nvalid = jnp.sum(m.astype(jnp.int32))
        return sel, jnp.arange(cap2, dtype=jnp.int32) < nvalid, nvalid

    def flag(ecount, over):
        """溢出标记:生产者的,或(超集边表)本模型 cutoff 内的边超过 cap2。没有超集边表时 HLO 与 2026-12-16 逐字相同。"""
        f = ecount[1] > 0
        return (f if over is None else f | over).astype(jnp.int32)

    ncap = superset if superset is not None else cap2  # 共享输入的长度

    if vec_in:  # 共享边向量(§10):能量只是 vec 的函数,对 vec 求导;力由 edge_builder 的反向实例汇总
        def body_vec(edg, ecount, vec, box, g, flag_in):
            ci = jnp.clip(edg[:, 0], 0, n - 1)
            cj = jnp.clip(edg[:, 1], 0, n - 1)
            if superset is not None:
                sel, cmask, nvalid = pick(edg, ecount, vec)
                e, gv, extra = value_and_grads(lambda v, dh, g: edges(ci[sel], cj[sel], cmask, v[sel], g, dh, box), vec, g)
                over = nvalid > cap2
            else:
                cmask = (jnp.arange(cap2, dtype=jnp.int32) < jnp.minimum(ecount[0], cap2)) & (ci != cj)
                e, gv, extra = value_and_grads(lambda v, dh, g: edges(ci, cj, cmask, v, g, dh, box), vec, g)
                over = None
            return (jnp.zeros((n, 3), jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                    jnp.maximum(flag_in, flag(ecount, over)), gv.astype(jnp.float64)) + extra

        if quantities:
            def fn(edges_in, ecount, vec, *rest):
                rest = list(rest)
                box = rest.pop(0) if virial else None
                return body_vec(edges_in, ecount, vec, box, rest.pop(0) if n_glob else None, rest[2])
        elif n_glob:
            def fn(edges_in, ecount, vec, globals_in, forces_in, energy_in, flag_in, gvec_in):
                return body_vec(edges_in, ecount, vec, None, globals_in, flag_in)
        else:
            def fn(edges_in, ecount, vec, forces_in, energy_in, flag_in, gvec_in):
                return body_vec(edges_in, ecount, vec, None, None, flag_in)
        spec = [jax.ShapeDtypeStruct((ncap, 2), jnp.int32), jax.ShapeDtypeStruct((2,), jnp.int32),
                jax.ShapeDtypeStruct((ncap, 3), jnp.float64)]
        if virial:
            spec.append(jax.ShapeDtypeStruct((3, 3), jnp.float64))
        if n_glob:
            spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
        spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
                 jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((ncap, 3), jnp.float64)]
        return fn, tuple(spec + extra_spec(n, quantities, n_glob))

    if energy_only:
        def energy_of(pos, edg, ecount, box, g):
            ci, cj = jnp.clip(edg[:, 0], 0, n - 1), jnp.clip(edg[:, 1], 0, n - 1)
            return energy(pos, ci, cj, (jnp.arange(cap2, dtype=jnp.int32) < jnp.minimum(ecount[0], cap2)) & (ci != cj), box, g)
        return energy_of

    if shared:  # 共享边:edges / ecount 来自生产者模块(压实顺序同 select:候选对的原顺序)
        def body_shared(pos, edg, ecount, box, g, flag_in):
            ci = jnp.clip(edg[:, 0], 0, n - 1)
            cj = jnp.clip(edg[:, 1], 0, n - 1)
            over = None
            if superset is not None:
                sel, cmask, nvalid = pick(edg, ecount, min_image((pos[cj] - pos[ci]).astype(jnp.float64), box))
                ci, cj, over = ci[sel], cj[sel], nvalid > cap2
            else:
                cmask = (jnp.arange(cap2, dtype=jnp.int32) < jnp.minimum(ecount[0], cap2)) & (ci != cj)
            e, grad, extra = value_and_grads(lambda x, dh, g: energy(x, ci, cj, cmask, box, g, dh), pos, g)
            return ((-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                    jnp.maximum(flag_in, flag(ecount, over))) + extra

        if quantities:
            def fn(pos, edges_in, ecount, box, *rest):
                return body_shared(pos, edges_in, ecount, box, rest[0] if n_glob else None, rest[2 + bool(n_glob)])
        elif n_glob:
            def fn(pos, edges_in, ecount, box, globals_in, forces_in, energy_in, flag_in):
                return body_shared(pos, edges_in, ecount, box, globals_in, flag_in)
        else:
            def fn(pos, edges_in, ecount, box, forces_in, energy_in, flag_in):
                return body_shared(pos, edges_in, ecount, box, None, flag_in)
        spec = [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((ncap, 2), jnp.int32),
                jax.ShapeDtypeStruct((2,), jnp.int32), jax.ShapeDtypeStruct((3, 3), jnp.float64)]
        if n_glob:
            spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
        spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
                 jax.ShapeDtypeStruct((1,), jnp.int32)]
        return fn, tuple(spec + extra_spec(n, quantities, n_glob))

    # 参数名会写进 MLIR(jax.arg_info):无全局参数时与旧 export_dpa4.py 的 fn 同名,HLO 才能逐字相同
    if quantities:
        def fn(pos, pairs, counts, box, *rest):
            return body(pos, pairs, counts, box, rest[0] if n_glob else None, rest[2 + bool(n_glob)])
    elif n_glob:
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
    return fn, tuple(spec + extra_spec(n, quantities, n_glob))


def quantity_shape(q, n, n_glob):
    return {"virial": (9,), "atom_energies": (n,), "parameter_derivatives": (n_glob,)}[q]


def extra_spec(n, quantities, n_glob=0):
    """附加量的输入(donate 给同形状的输出)。"""
    import jax
    import jax.numpy as jnp
    return [jax.ShapeDtypeStruct(quantity_shape(q, n, n_glob), jnp.float64) for q in quantities]


def make_fn_positions(model, n, n_glob=0, quantities=()):
    """基本形式:E(pos, box, g),邻居由模型自己处理。"""
    import jax
    import jax.numpy as jnp

    virial, atoms, dg = "virial" in quantities, "atom_energies" in quantities, "parameter_derivatives" in quantities

    def energy(pos, box, g):
        return model.energy(pos.astype(jnp.float64), box, g)

    def energy_q(pos, dh, box, g):
        x = pos.astype(jnp.float64)
        if virial:  # 分数坐标固定:坐标与盒一起形变(dh 的值为 0)
            x, box = x + (jax.lax.stop_gradient(x) @ inv3(box, jnp)) @ dh, box + dh
        return model.energy_atoms(x, box, g) if atoms else model.energy(x, box, g)

    def body(pos, box, g, flag_in):
        if quantities:
            val, (grad, gh, *gg) = jax.value_and_grad(energy_q, argnums=(0, 1, 3) if dg else (0, 1), has_aux=atoms)(pos, jnp.zeros((3, 3)), box, g)
            e, ea = val if atoms else (val, None)
            return ((-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64), flag_in) + tuple(
                jnp.reshape(gh, (9,)) if q == "virial" else gg[0].astype(jnp.float64) if q == "parameter_derivatives" else ea.astype(jnp.float64)
                for q in quantities)
        e, grad = jax.value_and_grad(energy)(pos, box, g)
        return (-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64), flag_in

    if quantities:
        def fn(pos, box, *rest):
            return body(pos, box, rest[0] if n_glob else None, rest[2 + bool(n_glob)])
    elif n_glob:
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
    return fn, tuple(spec + extra_spec(n, quantities, n_glob))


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
    ap.add_argument("--region", default=None, help="JSON region file (molink.jaxmlp.region): the model sees only these atoms of the "
                    "System; replaces --symbols / --cfg; --eval-pos then holds all System atoms")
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
    ap.add_argument("--superset-capacity", type=int, default=None,
                    help="shared forms: length of the shared edge list, which may hold edges beyond this model's cutoff "
                         "(edge_builder with a larger rcut_nm); --pair-capacity is then this model's own edge capacity")
    ap.add_argument("--quantities", default="",
                    help="comma list of extra outputs: virial (needs --periodic), atom_energies (needs an adapter with "
                         "edge_energy_atoms / energy_atoms); read with MOLINKForce.getModuleVirial / getModuleAtomEnergies; "
                         "parameter_derivatives (dE/dg of the model's globals; MOLINKForce.addEnergyParameterDerivative)")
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
    region = None
    if a.region:
        from molink.jaxmlp import region as region_
        if a.cfg or a.symbols:
            raise SystemExit("export: --region replaces --symbols / --cfg")
        if (a.shared_edges or a.shared_vec) and a.superset_capacity is None:
            raise SystemExit("export: --region with --shared-edges / --shared-vec needs --superset-capacity (the shared edge list may hold "
                             "edges of other regions; the model selects its own)")
        region = region_.load(a.region)
        if a.shared_vec and region.get("links"):
            raise SystemExit("export: --shared-vec does not work with link atoms (use --shared-edges or the plain form)")
        sym, periodic = region["symbols"] + ["H"] * len(region.get("links", [])), a.periodic   # 链接原子是 H,排在最后
    elif a.cfg:
        c = np.load(a.cfg)
        sym = [str(s) for s in c[f"{a.case}/sym"]]
        periodic = bool(c[f"{a.case}/periodic"])
    else:
        sym = a.symbols.split(",")
        periodic = a.periodic
    n = region["n_system"] if region else len(sym)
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
    if region:
        model = region_.RegionModel(model, region)
    member = getattr(model, "member", None)
    gnames = list(getattr(model, "globals", []) or [])
    gdef = [float(x) for x in (getattr(model, "globals_default", None) or [0.0] * len(gnames))]
    if len(gdef) != len(gnames):
        raise SystemExit(f"export: globals_default has {len(gdef)} values for {len(gnames)} globals")
    ng = len(gnames)
    quant = tuple(q for q in QUANTITIES if q in a.quantities.split(","))
    if set(filter(None, a.quantities.split(","))) - set(QUANTITIES):
        raise SystemExit(f"export: --quantities {a.quantities!r}: known are {', '.join(QUANTITIES)}")
    if "virial" in quant and not periodic:
        raise SystemExit("export: --quantities virial needs a periodic system")
    need = "energy_atoms" if form == "positions" else "edge_energy_atoms"
    if "atom_energies" in quant and not hasattr(model, need):
        raise SystemExit(f"export: --quantities atom_energies: the adapter {a.model} has no {need}()")
    if "parameter_derivatives" in quant and not ng:
        raise SystemExit(f"export: --quantities parameter_derivatives: the adapter {a.model} has no globals")
    nq = len(quant)
    if a.shared_vec:
        if form != "edges" or not a.pair_capacity:
            raise SystemExit("export: --shared-vec needs an edge_energy model and --pair-capacity")
        form = "shared_vec"
        fn, spec = make_fn(model, n, None, periodic, a.pair_capacity, ng, vec_in=True, superset=a.superset_capacity, quantities=quant, member=member)
        first = 3 + ("virial" in quant) + bool(ng)   # 全局参数是一个输入,不论几个
        donate = tuple(range(first, first + 4 + nq))
    elif a.shared_edges:
        if form != "edges" or not a.pair_capacity:
            raise SystemExit("export: --shared-edges needs an edge_energy model and --pair-capacity")
        form = "shared_edges"
        fn, spec = make_fn(model, n, None, periodic, a.pair_capacity, ng, shared=True, superset=a.superset_capacity, quantities=quant, member=member)
        donate = tuple(range(4 + bool(ng), 7 + bool(ng) + nq))
    elif form == "edges":
        if a.capacity is None:
            raise SystemExit("export: edges form needs --capacity")
        fn, spec = make_fn(model, n, a.capacity, periodic, a.pair_capacity, ng, quantities=quant, member=member)
        donate = tuple(range(4 + bool(ng), 7 + bool(ng) + nq))
    else:
        fn, spec = make_fn_positions(model, n, ng, quant)
        donate = tuple(range(2 + bool(ng), 5 + bool(ng) + nq))
    if a.superset_capacity is not None and (form not in ("shared_edges", "shared_vec") or a.superset_capacity < a.pair_capacity):
        raise SystemExit("export: --superset-capacity needs --shared-edges or --shared-vec and must be >= --pair-capacity")
    buf_cap = a.superset_capacity or a.pair_capacity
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
            "signature": signature(form, ng, quant), "arch": None, **({"quantities": list(quant)} if quant else {}),
            **({"region": {k: region[k] for k in ("atoms", "links") if k in region}} if region else {})}
    if form == "edges":
        meta.update({"rcut_nm": float(model.rcut_nm), "capacity": a.capacity,
                     "pair_capacity": a.pair_capacity if a.pair_capacity else a.capacity,
                     "compact": bool(a.pair_capacity)})
    elif form in ("shared_edges", "shared_vec"):
        meta.update({"rcut_nm": float(model.rcut_nm), "pair_capacity": buf_cap})  # 共享缓冲的长度
        if a.superset_capacity is not None:
            meta.update({"accepts_superset": True, "model_pair_capacity": a.pair_capacity})
        if region:   # 模块自报契约用:边表至少要含这些原子之间的边
            meta["region_atoms"] = region_.ranges(region["atoms"])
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
        from molink.jaxmlp import vendor
        vendor.write(a.out, [vendor.cueq_entry(preload, ops_jax, cueq.versions())])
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
            fn, _ = make_fn(ref_model, n, a.capacity, periodic, a.pair_capacity, ng, quantities=quant, member=member)
        elif form == "shared_edges":
            fn, _ = make_fn(ref_model, n, None, periodic, a.pair_capacity, ng, shared=True, superset=a.superset_capacity, quantities=quant,
                            member=member)
        elif form == "shared_vec":
            fn, _ = make_fn(ref_model, n, None, periodic, a.pair_capacity, ng, vec_in=True, superset=a.superset_capacity,
                            quantities=quant, member=member)
        else:
            fn, _ = make_fn_positions(ref_model, n, ng, quant)
        eval_device = jax.devices("cpu")[0]
    else:
        eval_device = None

    def model_pairs(pos, box):   # 参考值用的对表;区域模型只要区域内的对
        if not region:
            return brute_pairs(pos, box, float(model.rcut_nm))
        return np.asarray(region["atoms"], np.int32)[brute_pairs(pos[region["atoms"]], box, float(model.rcut_nm))]
    for k, pos_path in enumerate(a.eval_pos.split(",") if a.eval_pos else []):
        tag = tags[k] if k < len(tags) else str(k)
        pos = np.load(pos_path).astype(np.float64)
        box = np.load(a.eval_box) if a.eval_box else None
        b = np.asarray(box if box is not None else np.eye(3), np.float64)
        gl = [np.asarray(gdef, np.float64)] if ng else []
        tail = [np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32)]
        qtail = [np.zeros(quantity_shape(q, n, ng)) for q in quant]
        npairs = None
        if form == "edges":
            pairs = model_pairs(pos, box if periodic else None)
            if len(pairs) > a.capacity:
                raise SystemExit(f"eval: {len(pairs)} pairs > capacity {a.capacity}")
            buf = np.zeros((a.capacity, 2), np.int32)
            buf[:len(pairs)] = pairs
            counts = np.array([0, len(pairs), a.capacity], np.int32)
            args = [pos.astype(np.float32), buf, counts, b] + gl + tail
            npairs = len(pairs)
        elif form == "shared_edges":
            pairs = model_pairs(pos, box if periodic else None)
            buf = np.zeros((buf_cap, 2), np.int32)
            k = min(len(pairs), buf_cap)
            buf[:k] = pairs[:k]
            args = [pos.astype(np.float32), buf, np.array([k, int(len(pairs) > buf_cap)], np.int32), b] + gl + tail
            npairs = len(pairs)
        elif form == "shared_vec":  # 参照:按导出函数的约定在 CPU 上算 vec(float32 坐标相减后转 double,最小镜像),力 = 汇总梯度
            pairs = model_pairs(pos, box if periodic else None)
            k = min(len(pairs), buf_cap)
            buf = np.zeros((buf_cap, 2), np.int32)
            buf[:k] = pairs[:k]
            p32 = pos.astype(np.float32)
            d = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(np.float64)
            if periodic:
                f = d @ np.linalg.inv(b)
                d = (f - np.round(f)) @ b
            d[k:] = 0.0
            args = [buf, np.array([k, int(len(pairs) > buf_cap)], np.int32), d] + gl + tail + \
                [np.zeros((buf_cap, 3))]
            if "virial" in quant:
                args.insert(3, b)
            npairs = len(pairs)
        else:
            args = [pos.astype(np.float32), b] + gl + tail
        with jax.default_matmul_precision(a.matmul_precision), \
                (jax.default_device(eval_device) if eval_device is not None else _nullcontext()):
            outs = jax.jit(fn)(*args, *qtail)
        f, e, flag = outs[0], outs[1], outs[2]
        if form == "shared_vec":  # 力 = 反向汇总:F_i += g, F_j -= g
            gv = np.asarray(outs[3])
            f = np.zeros((n, 3))
            np.add.at(f, buf[:k, 0], gv[:k])
            np.add.at(f, buf[:k, 1], -gv[:k])
        np.savez(os.path.join(a.out, f"cpu_ref_{tag}.npz"), E=float(np.asarray(e)[0]), F=np.asarray(f, np.float64),
                 pairs=-1 if npairs is None else npairs,
                 **{q: np.asarray(outs[len(outs) - nq + k]) for k, q in enumerate(quant)})
        print(f"cpu float32 reference [{tag}]: E={float(np.asarray(e)[0]):.6f} kJ/mol, pairs {npairs}, "
              f"flag={int(np.asarray(flag)[0])}", flush=True)


if __name__ == "__main__":
    main()
