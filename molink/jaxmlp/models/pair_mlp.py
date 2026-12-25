"""JAX 小对势 MLP(按边形式;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 2:证明换模型不改工具代码)。
物理上不代表任何体系,只用于验证底座。

E = Σ_无序对 fc(r)·[A_ab·exp(−r/0.03) + MLP_ab(r)],fc(r) = ½(cos(π·r/rc) + 1),rc = 0.5 nm;
MLP_ab:8 个高斯径向基 → 16(tanh)→ 1,按元素对 (a, b) 各一套参数(对称:用 min/max 下标)。单位 nm、kJ/mol。
参数存 npz(make_params 生成);config:{"params": <npz>, "rcut_nm": <rc,缺省 0.5>}。不声明 handles_padding:空槽由导出工具填 (2·rc, 0, 0)。
"""
import numpy as np

RC = 0.5
NB, NH = 8, 16


def make_params(path, species, seed):
    rng = np.random.default_rng(seed)
    t = len(species)
    np.savez(path, species=np.array(species), A=rng.uniform(50.0, 100.0, (t, t)),
             W1=rng.normal(0, 0.5, (t, t, NB, NH)), b1=rng.normal(0, 0.1, (t, t, NH)),
             W2=rng.normal(0, 0.5, (t, t, NH)), b2=rng.normal(0, 0.1, (t, t)))


class PairMLP:
    name = "pair_mlp"

    def __init__(self, params, symbols, rcut_nm=RC):
        import jax.numpy as jnp
        self.species = [str(s) for s in params["species"]]
        self.rcut_nm = float(rcut_nm)
        self._t = jnp.asarray(self.type_index(symbols), dtype=jnp.int64)
        self._p = {k: jnp.asarray(params[k]) for k in ("A", "W1", "b1", "W2", "b2")}
        self._mu = jnp.linspace(0.05, self.rcut_nm, NB)

    def type_index(self, symbols):
        bad = sorted({s for s in symbols if s not in self.species})
        if bad:
            raise ValueError(f"pair_mlp: element(s) {bad} not in {self.species}")
        return [self.species.index(s) for s in symbols]

    def with_types(self, t):
        """元素换成运行时的输入 t(type_index 的下标,原子数不变);molink.jaxmlp.batch.MixedBatch(reserve=…) 用。"""
        import copy
        m = copy.copy(self)
        m._t = t
        return m

    def edge_energy(self, src, dst, vec_nm, mask, g):
        import jax.numpy as jnp
        return 0.5 * jnp.sum(self._edges(src, dst, vec_nm, mask))  # 每个无序对两条有向边,各算一半

    def edge_energy_atoms(self, src, dst, vec_nm, mask, g):
        """(E, 每原子能量):每条有向边的一半能量归中心原子 dst。"""
        import jax.numpy as jnp
        e = self._edges(src, dst, vec_nm, mask)
        return 0.5 * jnp.sum(e), jnp.zeros(self._t.shape[0], e.dtype).at[dst].add(0.5 * e)

    def _edges(self, src, dst, vec_nm, mask):
        import jax.numpy as jnp
        r = jnp.sqrt(jnp.sum(vec_nm * vec_nm, axis=1))
        a, b = self._t[src], self._t[dst]
        lo, hi = jnp.minimum(a, b), jnp.maximum(a, b)
        p = self._p
        rb = jnp.exp(-((r[:, None] - self._mu[None, :]) / 0.05) ** 2)
        h = jnp.tanh(jnp.einsum("ek,ekh->eh", rb, p["W1"][lo, hi]) + p["b1"][lo, hi])
        mlp = jnp.sum(h * p["W2"][lo, hi], axis=1) + p["b2"][lo, hi]
        fc = 0.5 * (jnp.cos(jnp.pi * jnp.minimum(r, self.rcut_nm) / self.rcut_nm) + 1.0)
        e = fc * (p["A"][lo, hi] * jnp.exp(-r / 0.03) + mlp)
        return jnp.where(mask, e, 0.0)


def load(config, symbols):
    return PairMLP(np.load(config["params"]), symbols, config.get("rcut_nm", RC))


def reference(model, pos, box):
    """CPU float64 参照:暴力对表 + jax.grad(不经导出工具的选对 / 压实 / 空槽填充,也不经 PJRT)。box 为 None 时不做最小镜像。"""
    import jax
    import jax.numpy as jnp
    from molink.jaxmlp.export import brute_pairs
    pairs = brute_pairs(np.asarray(pos, np.float64), box, model.rcut_nm)
    i, j = jnp.asarray(pairs[:, 0], jnp.int64), jnp.asarray(pairs[:, 1], jnp.int64)

    def E(x):
        d = x[j] - x[i]
        if box is not None:
            B = jnp.asarray(box, jnp.float64)
            f = d @ jnp.linalg.inv(B)
            d = (f - jnp.round(f)) @ B
        src, dst = jnp.concatenate([j, i]), jnp.concatenate([i, j])
        return model.edge_energy(src, dst, jnp.concatenate([d, -d]), jnp.ones(2 * len(pairs), bool), None)

    e, g = jax.value_and_grad(E)(jnp.asarray(pos, jnp.float64))
    return float(e), -np.asarray(g)
