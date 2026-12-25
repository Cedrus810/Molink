"""一次算很多个构型 × 很多组全局参数(2026-12-23;docs/DESIGN_2026-12-23_BATCH.md)。轨迹重计算、多状态能量用;MD 里照旧用 JaxForce。

  b = BatchModel("导出目录", batch=32)                 # 导出目录 = molink.jaxmlp.export 的 --out;模型按 meta.json 重建,不用 .pjrt
  r = b.evaluate(positions, boxes)                     # T×N×3、T×3×3(数当作 nm,也收 OpenMM 的 Quantity):{"energy": T}
  r = b.evaluate(positions, boxes, want=("energy", "forces"))
  r = b.evaluate(positions, boxes, states=[[0.0], [0.5], [1.0]])   # S 组全局参数:energy 是 T×S,同一帧的近邻只挑一次

want 里可以有 energy、forces、virial(周期)、parameter_derivatives(模型要有全局参数)、atom_energies;每项的形状是 (T,) + 单个构型的形状,
给了 states 时是 (T, S) + …。全局参数不给时取导出时的缺省值。
batch = 一次在 GPU 上算几个 (构型, 参数);它只影响速度和显存,由调用方定。进程要 import jax,第一次调用时编译。
近邻:每帧在 GPU 上挑 r < rcut 的对,小体系看全部原子对,大体系用元胞表(molink.jaxmlp.neighbors;自动选,neighbors="all" / "cells" 可指定,
边表相同);区域模型只看区域内的原子。截断内的对数超过容量时自动放大容量重编。
含 cuEquivariance 的导出(meta 格式 molink.jaxmlp/2)用同一个模型不带 custom_call 的版本(适配器的 reference_adapter)。
几个不同的体系(原子数、元素、盒子都可以不同)一起算:
  m = MixedBatch("导出目录", [["O","H","H"], ["C","H","H","H","H"]], batch=16)   # 每个体系的元素
  r = m.evaluate([x0, x1], [h0, h1])      # 每个体系 T×N_k×3、T×3×3(都不给 = 非周期):{"energy": T×K, "forces": [T×N_k×3…]}
体系拼成一张互不相连的图,只用导出目录里的模型与参数(原子数、周期性不必相同);模型要按边、给得出每原子能量。体系的组成变了要重新编译;
常换组成时按上限留位,换的时候不重编:
  m = MixedBatch("导出目录", 第一组, batch=16, reserve={"atoms": 400, "systems": 16}); m.evaluate(…); m.set_systems(第二组); m.evaluate(…)
显存:没设 XLA_PYTHON_CLIENT_PREALLOCATE、且 jax 还没 import 时设成 false,与同一进程里的 OpenMM 共用一张卡。
"""
from __future__ import annotations

import os

WANT = ("energy", "forces", "virial", "atom_energies", "parameter_derivatives")


class BatchModel:
    def __init__(self, model_dir: str, batch: int, pair_capacity: int | None = None, neighbors: str | None = None):
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError(f"BatchModel: batch must be an int >= 1; got {batch!r}")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np
        from molink.jaxmlp.export import form_of, load_adapter
        from molink.jaxmlp.force import neighbor_atoms, read_meta
        m = self.meta = read_meta(model_dir)
        self.batch, self.n, self.periodic = batch, int(m["n_atoms"]), bool(m["periodic"])
        self.globals, self.defaults = list(m.get("globals") or []), [float(x) for x in m.get("globals_default") or []]
        model = load_adapter(m["model_adapter"], m["model_config"], m["symbols"].split(","))
        if m["format"] == "molink.jaxmlp/2":
            if not hasattr(model, "reference_adapter"):
                raise ValueError(f"BatchModel: {model_dir} needs cuEquivariance calls and its adapter has no version without them (reference_adapter)")
            model = model.reference_adapter()
        if m.get("region"):
            from molink.jaxmlp.region import RegionModel
            model = RegionModel(model, {**m["region"], "n_system": self.n, "symbols": m["symbols"].split(",")})
        self.model, self.edges = model, form_of(model) == "edges"
        if self.edges:
            from molink.jaxmlp.neighbors import Neighbors
            self._atoms = np.asarray(neighbor_atoms(m), np.int32)
            self.near = Neighbors([len(self._atoms)], model.rcut_nm, pair_capacity or m.get("model_pair_capacity") or m["pair_capacity"], neighbors)
        self._made = {}

    # ---- jax 函数 ----
    def _select(self):
        """F 帧 → 每帧的边表、(边数, 溢出)、边数、最挤元胞的原子数;逐帧做(lax.map),不让挑近邻的中间量乘上帧数。判定同导出函数的 select。"""
        import jax
        import jax.numpy as jnp
        from molink.jaxmlp.export import inv3
        near, periodic, atoms = self.near, self.periodic, jnp.asarray(self._atoms)
        cap = near.capacity

        def one(a):
            pos, box = a[0][atoms], a[1]
            inv = inv3(box, jnp)

            def dist2(i, j):
                d = (pos[j] - pos[i]).astype(jnp.float64)
                if periodic:
                    f = d @ inv
                    d = (f - jnp.round(f)) @ box
                return jnp.sum(d * d, axis=1)
            edg, k, occ = near.select(pos, box[None], inv[None], dist2, periodic)
            edg = jnp.where((jnp.arange(cap) < k)[:, None], atoms[edg], 0)   # 区域内的编号 → System 的编号
            return edg, jnp.stack([jnp.minimum(k, cap), (k > cap).astype(jnp.int32)]), k, occ
        return jax.jit(lambda pos, box: jax.lax.map(one, (pos, box)))

    def _edges(self, pos, box):
        import numpy as np
        self.near.decide(pos[:, self._atoms], box[:, None], self.periodic)
        while True:
            edg, ecount, k, occ = self._get(("select",) + self.near.key, self._select)(pos, box)
            if not self.near.grow(int(np.max(k)), int(np.max(occ))):
                return edg, ecount
            self._made = {}

    @property
    def capacity(self):
        return self.near.capacity

    def _function(self, want):
        import jax
        import jax.numpy as jnp
        from molink.jaxmlp.export import QUANTITIES, make_fn, make_fn_positions, quantity_shape
        q, ng = tuple(x for x in QUANTITIES if x in want), len(self.globals)
        if self.edges:
            fn, _ = make_fn(self.model, self.n, None, self.periodic, self.capacity, ng, shared=True, quantities=q)
        else:
            fn, _ = make_fn_positions(self.model, self.n, ng, q)

        def one(pos, box, g, edg, ecount):
            head = (pos, edg, ecount, box) if self.edges else (pos, box)
            out = fn(*head, *((g,) if ng else ()), jnp.zeros((self.n, 3), jnp.float32), jnp.zeros(1), jnp.zeros(1, jnp.int32),
                     *[jnp.zeros(quantity_shape(x, self.n, ng)) for x in q])
            named = {"forces": out[0], "energy": out[1][0], **dict(zip(q, out[3:]))}
            return {k: named[k] for k in want}   # 没要的(如力)由 XLA 去掉

        def run(pos, box, edg, ecount, frame, g):   # frame:每一项用第几帧
            take = (pos[frame], box[frame], g, edg[frame] if self.edges else None, ecount[frame] if self.edges else None)
            return jax.vmap(one, in_axes=(0, 0, 0) + ((0, 0) if self.edges else (None, None)))(*take)
        return jax.jit(run)

    def _get(self, key, make):
        if key not in self._made:
            self._made[key] = make()
        return self._made[key]

    # ---- 求值 ----
    def evaluate(self, positions, boxes=None, states=None, want=("energy",)) -> dict:
        import jax
        import numpy as np
        want = tuple(w for w in WANT if w in want) if not set(want) - set(WANT) else None
        if not want:
            raise ValueError(f"BatchModel: want must list some of {list(WANT)}")
        if "virial" in want and not self.periodic or "parameter_derivatives" in want and not self.globals:
            raise ValueError("BatchModel: virial needs a periodic model, parameter_derivatives a model with global parameters")
        if "atom_energies" in want and not hasattr(self.model, "edge_energy_atoms" if self.edges else "energy_atoms"):
            raise ValueError("BatchModel: this model gives no atom energies")
        from molink.units import nm
        x = nm(positions).astype(np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.n, 3):
            raise ValueError(f"BatchModel: positions must be T x {self.n} x 3; got {x.shape}")
        T, ng = len(x), len(self.globals)
        if boxes is None:
            if self.periodic:
                raise ValueError("BatchModel: a periodic model needs boxes (T x 3 x 3)")
            boxes = np.eye(3)
        h = np.broadcast_to(nm(boxes), (T, 3, 3))
        g = np.asarray([self.defaults] if states is None else states, dtype=float)
        if g.ndim != 2 or g.shape[1] != ng:
            raise ValueError(f"BatchModel: states must be S x {ng} (the global parameters {self.globals}); got {g.shape}")
        S, B = len(g), self.batch
        F, out = max(1, B // S), {w: [] for w in want}
        with jax.default_matmul_precision(self.meta.get("matmul_precision", "highest")):
            for a in range(0, T, F):
                fr = np.minimum(np.arange(a, a + F), T - 1)       # 凑满 F 帧(形状固定,只编译一次),多出来的不要
                pos, box, edg, ecount = x[fr], h[fr], None, None
                if self.edges:
                    edg, ecount = self._edges(pos, box)
                fn = self._get((want, self.capacity if self.edges else 0), lambda: self._function(want))
                items = [(f, s) for f in range(min(F, T - a)) for s in range(S)]
                for i in range(0, len(items), B):
                    part = items[i:i + B]
                    pad = part + [part[-1]] * (B - len(part))
                    r = fn(pos, box, edg, ecount, np.array([f for f, _s in pad]), g[[s for _f, s in pad]])
                    for w in want:
                        out[w].append(np.asarray(r[w])[:len(part)])
        done = {w: np.concatenate(v) if v else np.zeros(0) for w, v in out.items()}
        return done if states is None else {w: v.reshape((T, S) + v.shape[1:]) for w, v in done.items()}


class MixedBatch:
    """K 个组成不同的体系 × T 帧;batch = 一次算几帧(每帧都含全部 K 个体系)。
    reserve={"atoms": 原子总数上限, "systems": 体系数上限}:按上限留位,set_systems 换组成时不重新编译(适配器要有 with_types)。"""

    def __init__(self, model_dir: str, systems: list, batch: int, pair_capacity: int | None = None, neighbors: str | None = None,
                 reserve: dict | None = None):
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError(f"MixedBatch: batch must be an int >= 1; got {batch!r}")
        if reserve is not None and (not isinstance(reserve, dict) or set(reserve) != {"atoms", "systems"}
                                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in reserve.values())):
            raise ValueError(f"MixedBatch: reserve must be {{'atoms': n, 'systems': k}}; got {reserve!r}")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        jax.config.update("jax_enable_x64", True)
        from molink.jaxmlp.force import read_meta
        self.meta, self.batch, self.reserve = read_meta(model_dir), batch, dict(reserve) if reserve else None
        self.defaults, self._pair_capacity, self._neighbors = [float(x) for x in self.meta.get("globals_default") or []], pair_capacity, neighbors
        self.model = None
        self.set_systems(systems)

    def set_systems(self, systems: list) -> None:
        """换一组体系(每个体系的元素)。有 reserve 且放得下时不重新编译;放不下时上限放大到 1.2 倍再编一次。没有 reserve 时总要重编。"""
        import numpy as np
        if not systems or not all(isinstance(s, (list, tuple)) and s for s in systems):
            raise ValueError("MixedBatch: systems must be a non-empty list, one list of element symbols per system")
        symbols, r = [e for s in systems for e in s], dict(self.reserve) if self.reserve else None
        if r:
            for k, need in (("atoms", len(symbols)), ("systems", len(systems))):
                if need > r[k]:
                    r[k] = int(1.2 * need) + 1
        if self.model is None or not r or r != self.reserve:
            from molink.jaxmlp.neighbors import Neighbors
            model = self._load(symbols + symbols[:1] * (r["atoms"] - len(symbols) if r else 0))   # 占位原子:哪种元素都行
            types = model.type_index(symbols) if r else None
            near = Neighbors([len(s) for s in systems], model.rcut_nm, self._pair_capacity or 32 * len(symbols), self._neighbors,
                             (r["atoms"], r["systems"]) if r else None)   # 容量是起始值,不够时自动放大
            self.model, self.near, self._made = model, near, {}
        else:
            types = self.model.type_index(symbols)   # 不认识的元素在这里报错,原来的体系不变
            self.near.set_sizes([len(s) for s in systems])
        self.reserve, self.sizes = r, [len(s) for s in systems]
        self.start = np.concatenate([[0], np.cumsum(self.sizes)])
        self._types = None if types is None else np.concatenate([types, np.zeros(r["atoms"] - len(types), np.int64)]).astype(np.int64)

    def _load(self, symbols):
        from molink.jaxmlp.export import load_adapter
        m = self.meta
        model = load_adapter(m["model_adapter"], m["model_config"], symbols)
        if m["format"] == "molink.jaxmlp/2":
            model = model.reference_adapter()
        if not hasattr(model, "edge_energy_atoms"):
            raise ValueError(f"MixedBatch: {m['model_adapter']} has no edge_energy_atoms (an edges model that gives atom energies)")
        if self.reserve and not hasattr(model, "with_types"):
            raise ValueError(f"MixedBatch: reserve: {m['model_adapter']} has no with_types (elements as an input)")
        return model

    @property
    def capacity(self):
        return self.near.capacity

    def _function(self, periodic, want):
        import jax
        import jax.numpy as jnp
        near, cap, rc = self.near, self.capacity, float(self.model.rcut_nm)
        pad = not getattr(self.model, "handles_padding", False)

        def run(pos, box, g, dyn):   # dyn:有 reserve 时的 {"types", "which", "pairs"};没有时元素与体系归属是常数
            model = self.model.with_types(dyn["types"]) if dyn else self.model
            which, K = jnp.asarray(dyn["which"] if dyn else near.which), box.shape[1]

            def vectors(pos, box, inv, i, j):   # 每条边用自己那个体系的盒子
                d = (pos[j] - pos[i]).astype(jnp.float64)
                if periodic:
                    f = jnp.einsum("ea,eab->eb", d, inv[which[i]])
                    d = jnp.einsum("ea,eab->eb", f - jnp.round(f), box[which[i]])
                return d

            def select(a):
                pos, box, inv = a
                return near.select(pos, box, inv, lambda i, j: jnp.sum(vectors(pos, box, inv, i, j) ** 2, axis=1), periodic, dyn)

            def energy(pos, box, inv, edg, k, g):
                i, j, mask = edg[:, 0], edg[:, 1], jnp.arange(cap) < k
                d = vectors(pos, box, inv, i, j)
                src, dst = jnp.concatenate([j, i]).astype(jnp.int64), jnp.concatenate([i, j]).astype(jnp.int64)
                vec, mask = jnp.concatenate([d, -d]), jnp.concatenate([mask, mask])
                if pad:   # 空槽填 (2·rcut, 0, 0),同导出函数
                    vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rc, 0.0, 0.0]))
                e, ea = model.edge_energy_atoms(src, dst, vec, mask, g)
                return e, jax.ops.segment_sum(ea.astype(jnp.float64), which, num_segments=K)

            def one(pos, box, inv, edg, k, g):
                if "forces" in want:
                    (_e, es), grad = jax.value_and_grad(energy, has_aux=True)(pos, box, inv, edg, k, g)
                    return {"energy": es, "forces": -grad}
                return {"energy": energy(pos, box, inv, edg, k, g)[1]}
            inv = jnp.linalg.inv(box)
            edg, k, occ = jax.lax.map(select, (pos, box, inv))
            return jax.vmap(one, in_axes=(0, 0, 0, 0, 0, None))(pos, box, inv, edg, jnp.minimum(k, cap), g), k, occ
        return jax.jit(run)

    def evaluate(self, positions: list, boxes: list | None = None, want=("energy",), globals_=None) -> dict:
        import jax
        import numpy as np
        from molink.units import nm
        K, B = len(self.sizes), self.batch
        want = tuple(sorted(set(want) | {"energy"}))
        if set(want) - {"energy", "forces"}:
            raise ValueError(f"MixedBatch: want must list some of ['energy', 'forces']; got {want!r}")
        x = [nm(p).astype(np.float32) for p in positions]
        T = len(x[0]) if x else 0
        if len(x) != K or any(p.shape != (T, n, 3) for p, n in zip(x, self.sizes)):
            raise ValueError(f"MixedBatch: positions must be one T x N x 3 array per system, N = {self.sizes}, with the same T; got {[p.shape for p in x]}")
        if boxes is not None and len(boxes) != K:
            raise ValueError(f"MixedBatch: boxes must be one per system ({K}); got {len(boxes)}")
        h = np.stack([np.broadcast_to(np.eye(3) if boxes is None else nm(boxes[k]), (T, 3, 3)) for k in range(K)], axis=1)
        x = np.concatenate(x, axis=1)
        if self.reserve:   # 占位原子放在原点,空的体系用单位盒子;最后多一个体系给占位原子
            x = np.concatenate([x, np.zeros((T, self.reserve["atoms"] - x.shape[1], 3), np.float32)], axis=1)
            h = np.concatenate([h, np.broadcast_to(np.eye(3), (T, self.reserve["systems"] + 1 - K, 3, 3))], axis=1)
        g = np.asarray(self.defaults if globals_ is None else globals_, float) if self.defaults else None
        out = {w: [] for w in want}
        with jax.default_matmul_precision(self.meta.get("matmul_precision", "highest")):
            for a in range(0, T, B):
                fr = np.minimum(np.arange(a, a + B), T - 1)
                self.near.decide(x[fr], h[fr], boxes is not None)
                while True:
                    dyn = self.near.inputs()
                    if dyn is not None:
                        dyn["types"] = self._types
                    key = (boxes is not None, want) + self.near.key
                    if key not in self._made:
                        self._made[key] = self._function(*key[:2])
                    r, k, occ = self._made[key](x[fr], h[fr], g, dyn)
                    if not self.near.grow(int(np.max(k)), int(np.max(occ))):
                        break
                    self._made = {}
                for w in want:
                    out[w].append(np.asarray(r[w])[:T - a])
        e = np.concatenate(out["energy"])[:, :K] if T else np.zeros((0, K))
        res = {"energy": e}
        if "forces" in want:
            F = np.concatenate(out["forces"])
            res["forces"] = [F[:, a:b] for a, b in zip(self.start[:-1], self.start[1:])]
        return res
