"""B2-5 探针模型适配器(molink.jaxmlp 按边形式;设计稿 §5.1)。模型定义与参数同 b1_probe.py(params.npz)。

与 B2-4 的区别:边表不再写死,由 molink.jaxmlp.export 从 OpenMM 邻居表传入(src = 邻居、dst = 中心,
vec_nm = x[src] − x[dst])。对应 B1 的记法:sender = src(取节点特征)、receiver = dst(散射求和),
B1 的 vec = pos[receiver] − pos[sender] = −vec_nm。

config: {"params": <npz>, "method": "uniform_1d" | "naive", "dtype": "float32" | "float64"}(后两项默认 uniform_1d / float32)
reference_adapter():同参数、method = "naive"、同 dtype(不含 custom_call,导出工具在 CPU 上算 --eval-pos 参照用)。
用法:PYTHONPATH=<repo>:<本目录> python -m molink.jaxmlp.export --model cueq_probe_model:load --custom-call-lib cueq ...
"""
from __future__ import annotations

from pathlib import Path

import b1_probe as b1


class CueqProbe:
    name = "cueq_probe_channelwise_tp"
    rcut_nm = b1.RCUT_NM
    handles_padding = True  # 空槽由本适配器处理(权重乘 mask = 0,向量填安全值)

    def __init__(self, config: dict, symbols):
        import jax.numpy as jnp
        self.config = dict(config)
        self.method = self.config.get("method", "uniform_1d")
        if self.method not in ("uniform_1d", "naive"):
            raise ValueError(f"cueq_probe: method must be uniform_1d or naive, got {self.method!r}")
        self.dtype = {"float32": jnp.float32, "float64": jnp.float64}[self.config.get("dtype", "float32")]
        self.symbols = list(symbols)
        self._t = jnp.asarray(self.type_index(symbols), dtype=jnp.int64)
        self._p = b1.cast_params(b1.load_params(Path(self.config["params"])), self.dtype)
        self._op = b1.make_operator(self.method, self.dtype)

    def type_index(self, symbols):
        bad = sorted({s for s in symbols if s not in ("O", "H")})
        if bad:
            raise ValueError(f"cueq_probe: element(s) {bad} not in ['O', 'H']")
        return [{"O": 0, "H": 1}[s] for s in symbols]

    def reference_adapter(self):
        return CueqProbe({**self.config, "method": "naive"}, self.symbols)

    def edge_energy(self, src, dst, vec_nm, mask, g):
        import jax.numpy as jnp
        dt = self.dtype
        vec = jnp.where(mask[:, None], -vec_nm.astype(dt), jnp.array([2.0 * b1.RCUT_NM, 0.0, 0.0], dtype=dt))
        r = jnp.sqrt(jnp.sum(vec * vec, axis=-1))
        weights = b1.radial_weights(r, mask, self._p, dt)
        harmonics = b1.edge_spherical_harmonics(vec, mask, dt)
        nodes = self._p["embedding"][self._t]
        out = self._op(weights, nodes, harmonics, src, dst)
        return jnp.sum(out[..., :b1.SCALAR_OUTPUT_DIM] @ self._p["readout"])


def load(config, symbols):
    return CueqProbe(config, symbols)
