"""验收用的模型:pair_mlp 加两个全局参数。E = soft·Σ_有向边 ½·e(r'),r' = sqrt(r² + alpha·0.01)(alpha 让短程变软,非线性;soft 也非线性进 r')。"""
import numpy as np
from molink.jaxmlp.models.pair_mlp import PairMLP


class Soft(PairMLP):
    name, globals, globals_default = "soft_pair", ["soft", "alpha"], [1.0, 0.2]

    def edge_energy(self, src, dst, vec, mask, g):
        return self.edge_energy_atoms(src, dst, vec, mask, g)[0]

    def edge_energy_atoms(self, src, dst, vec, mask, g):
        import jax.numpy as jnp
        r2 = jnp.sum(vec * vec, axis=1)
        k = jnp.sqrt((r2 + 0.01 * g[1] * (2.0 - g[0])) / r2)
        # 截断判据仍按原来的 r(边集不随参数变)
        e, ea = super().edge_energy_atoms(src, dst, vec * k[:, None], mask, None)
        return g[0] * e, g[0] * ea


def load(config, symbols):
    return Soft(np.load(config["params"]), symbols, config.get("rcut_nm", 0.5))
