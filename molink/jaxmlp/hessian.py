"""导出模型的二阶导数(P22,2026-12-24;docs/DESIGN_2026-12-24_SECOND_DERIVATIVES.md)。分析用,MD 里照旧用 JaxForce。

  h = HessianModel("导出目录", batch=16)                        # 同 BatchModel:按 meta.json 重建模型,区域模型、链接原子、全局参数都行
  r = h.hvp(positions, boxes, vectors)                          # T×N×3、T×3×3、每帧一个方向 T×N×3 → {"hvp": T×N×3},Hv = ∂²E/∂x² · v
  r = h.hvp(positions, boxes, vectors)                          # 每帧 V 个方向 T×V×N×3 → T×V×N×3,同一帧的能量与梯度只算一次
  r = h.hvp(positions, boxes, vectors, states=[[0.0], [1.0]], want=("energy", "forces", "hvp"))   # S 组全局参数:每一项是 (T, S) + …
  r = h.hvp(positions, boxes, want=("force_parameter_derivatives",))   # ∂F/∂g,T×G×N×3(= −∂²E/∂x∂g);不要方向
  A = h.operator(x, box, atoms=[…], masses=m)                   # 矩阵自由:A.matvec、A.matmat、A.dense()、A.linear_operator()(scipy)
单位 kJ/mol/nm²;坐标、盒子收 OpenMM 的 Quantity,方向是纯数。坐标按 float64 参与求导(力那条路径是 float32),模型内部的精度照导出时的。

做法:对 ∇E 做一次前向求导(jvp),不建矩阵。近邻固定为这一构型 r < rcut 的对:有原子对正好跨过截断时,二阶导数本来就不连续。
batch = 一次算几个方向;一帧的方向比它多时分几次算,少时几帧一起算。只影响速度和显存。
含 cuEquivariance 的导出用同一个模型不带 custom_call 的版本(同 BatchModel)。
"""
from __future__ import annotations

from molink.jaxmlp.batch import BatchModel

WANT = ("energy", "forces", "hvp", "force_parameter_derivatives")


class HessianModel(BatchModel):
    def _second(self, want):
        """(F 个构型, 每个 D 个方向) → want 里的各项。"""
        import jax
        import jax.numpy as jnp
        from molink.jaxmlp.export import make_fn
        ng = len(self.globals)
        if self.edges:
            energy = make_fn(self.model, self.n, None, self.periodic, self.capacity, ng, shared=True, energy_only=True)
        else:
            energy = lambda x, _edg, _k, box, g: self.model.energy(x, box, g)  # noqa: E731

        def one(x, box, g, edg, ecount, v):
            g = g if ng else None
            E = lambda x, g: energy(x, edg, ecount, box, g)  # noqa: E731
            along = lambda f, at, t: jax.jvp(f, (at,), (t,))[1]  # noqa: E731
            out = {}
            if "energy" in want or "forces" in want:
                e, dx = jax.value_and_grad(E)(x, g)
                out.update(energy=e.astype(jnp.float64), forces=-dx)
            if "hvp" in want:
                out["hvp"] = jax.vmap(lambda t: along(lambda y: jax.grad(E)(y, g), x, t))(v)
            if "force_parameter_derivatives" in want:
                out["force_parameter_derivatives"] = -jax.vmap(lambda t: along(lambda p: jax.grad(E)(x, p), g, t))(jnp.eye(ng))
            return {k: out[k] for k in want}
        return jax.jit(jax.vmap(one, in_axes=(0, 0, 0) + ((0, 0) if self.edges else (None, None)) + (0,)))

    def hvp(self, positions, boxes=None, vectors=None, states=None, want=("hvp",)) -> dict:
        import jax
        import numpy as np
        from molink.units import nm
        if not want or set(want) - set(WANT):
            raise ValueError(f"HessianModel: want must list some of {list(WANT)}; got {want!r}")
        want = tuple(w for w in WANT if w in want)
        x, n = nm(positions).astype(np.float64), self.n
        if x.ndim != 3 or x.shape[1:] != (n, 3) or not len(x):
            raise ValueError(f"HessianModel: positions must be T x {n} x 3; got {x.shape}")
        T, ng = len(x), len(self.globals)
        if boxes is None and self.periodic:
            raise ValueError("HessianModel: a periodic model needs boxes (T x 3 x 3)")
        h = np.broadcast_to(np.eye(3) if boxes is None else nm(boxes), (T, 3, 3))
        if ("hvp" in want) != (vectors is not None):
            raise ValueError("HessianModel: give vectors when (and only when) want has hvp")
        if "force_parameter_derivatives" in want and not ng:
            raise ValueError("HessianModel: force_parameter_derivatives needs a model with global parameters")
        v, single = np.zeros((T, 0, n, 3)), False
        if vectors is not None:
            v = np.asarray(vectors, float)
            single = v.ndim == 3
            v = v[:, None] if single else v
            if v.ndim != 4 or v.shape[0] != T or v.shape[2:] != (n, 3) or not v.shape[1]:
                raise ValueError(f"HessianModel: vectors must be {T} x {n} x 3 (one per frame) or {T} x V x {n} x 3; got {np.shape(vectors)}")
        g = np.asarray([self.defaults] if states is None else states, dtype=float)
        if g.ndim != 2 or g.shape[1] != ng:
            raise ValueError(f"HessianModel: states must be S x {ng} (the global parameters {self.globals}); got {g.shape}")
        V, S = v.shape[1], len(g)
        wide = max(V, ng if "force_parameter_derivatives" in want else 0, 1)     # 一个构型要几个方向
        F, D = (max(1, self.batch // wide), V) if wide <= self.batch else (1, min(V, self.batch))
        items = [(t, s) for t in range(T) for s in range(S)]
        out = {w: [] for w in want}
        with jax.default_matmul_precision(self.meta.get("matmul_precision", "highest")):
            for a in range(0, len(items), F):
                part = items[a:a + F]
                pad = part + [part[-1]] * (F - len(part))      # 形状固定,只编译一次
                fr, k = np.array([t for t, _s in pad]), len(part)
                edg = ecount = None
                if self.edges:
                    edg, ecount = self._edges(x[fr].astype(np.float32), h[fr])   # 判定同导出函数:float32 坐标
                rows = {w: [] for w in want}
                for b in range(0, max(V, 1), max(D, 1)):
                    now = want if b == 0 else ("hvp",)          # 其余各项只算一次
                    t = v[fr, b:b + D]
                    m = t.shape[1]
                    if m < D:
                        t = np.concatenate([t, np.zeros((F, D - m, n, 3))], axis=1)
                    fn = self._get(("second", now, self.capacity if self.edges else 0), lambda: self._second(now))
                    r = fn(x[fr], h[fr], g[[s for _t, s in pad]], edg, ecount, t)
                    for w in now:
                        rows[w].append(np.asarray(r[w])[:k, :m] if w == "hvp" else np.asarray(r[w])[:k])
                for w in want:
                    out[w].append(np.concatenate(rows[w], axis=1) if w == "hvp" else rows[w][0])
        done = {w: np.concatenate(q) for w, q in out.items()}
        if single and "hvp" in done:
            done["hvp"] = done["hvp"][:, 0]
        return done if states is None else {w: q.reshape((T, S) + q.shape[1:]) for w, q in done.items()}

    def operator(self, position, box=None, state=None, atoms=None, masses=None) -> "Operator":
        """一个构型的 Hessian。atoms 缺省是模型作用到的原子(区域模型:区域内的,加链接原子外侧的那个)。"""
        import numpy as np
        from molink.units import nm
        x, h = nm(position)[None], None if box is None else nm(box)[None]
        if atoms is None:
            m = getattr(self.model, "member", None)
            atoms = np.arange(self.n) if m is None else np.flatnonzero(m)
            links = getattr(self.model, "links", None)
            if links is not None:
                atoms = np.union1d(atoms, links["outside"])
        return Operator(lambda v: self.hvp(x, h, v[None], None if state is None else [state])["hvp"].reshape(v.shape), self.n, atoms, masses, self.batch)


class Operator:
    """对称矩阵 H(只取 atoms 这几个原子,3n×3n),只通过 H·v 用。masses(每个 System 原子,Da):换成 M^-1/2·H·M^-1/2,
    特征值是 ω²(ps⁻²)。apply:V×N×3 → V×N×3。"""

    def __init__(self, apply, n_atoms: int, atoms, masses=None, batch: int = 64):
        import numpy as np
        a = np.asarray(atoms)
        if a.ndim != 1 or not len(a) or a.dtype.kind not in "iu" or len(set(a.tolist())) != len(a) or a.min() < 0 or a.max() >= n_atoms:
            raise ValueError(f"Operator: atoms must be distinct indices in [0, {n_atoms}); got {atoms!r}")
        self._apply, self.n_atoms, self.atoms, self.batch = apply, n_atoms, a, batch
        self.shape, self.dtype, self._scale = (3 * len(a),) * 2, np.dtype(float), None
        if masses is not None:
            m = np.asarray(masses, float)
            if m.shape != (n_atoms,) or not (m[a] > 0).all():
                raise ValueError(f"Operator: masses must be one number per atom ({n_atoms}), > 0 for the chosen atoms")
            self._scale = np.repeat(1 / np.sqrt(m[a]), 3)

    def matmat(self, X):
        """3n×k → 3n×k。"""
        import numpy as np
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[0] != self.shape[0]:
            raise ValueError(f"Operator: needs {self.shape[0]} rows; got {X.shape}")
        s = 1.0 if self._scale is None else self._scale[:, None]
        v = np.zeros((X.shape[1], self.n_atoms, 3))
        v[:, self.atoms] = (s * X).T.reshape(X.shape[1], -1, 3)
        return s * self._apply(v)[:, self.atoms].reshape(X.shape[1], -1).T if X.shape[1] else np.zeros(X.shape)

    def matvec(self, x):
        import numpy as np
        return self.matmat(np.reshape(x, (-1, 1)))[:, 0]

    rmatmat, rmatvec, __matmul__ = matmat, matvec, lambda self, x: self.matvec(x) if getattr(x, "ndim", 1) == 1 else self.matmat(x)

    def dense(self):
        """整个矩阵,没有对称化:它与自己转置的差就是数值误差。"""
        import numpy as np
        n, I = self.shape[0], np.eye(self.shape[0])
        return np.concatenate([self.matmat(I[:, k:k + self.batch]) for k in range(0, n, self.batch)], axis=1)

    def linear_operator(self):
        """scipy.sparse.linalg.LinearOperator:给 eigsh、cg、minres 用。"""
        from scipy.sparse.linalg import LinearOperator
        return LinearOperator(self.shape, matvec=self.matvec, matmat=self.matmat, rmatvec=self.matvec, dtype=self.dtype)
