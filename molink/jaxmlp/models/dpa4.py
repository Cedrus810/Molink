"""DPA4(deepmd dpmodel 实现)的 jaxmlp 适配器(按边形式)。

由 sdk/examples/jax_dpa4/export_dpa4.py 搬来(to_jax_params、load_model、三处绕法原样),运算顺序与原 energy 相同:
导出工具给 vec_nm = x[src] − x[dst](nm),这里 ×10 换成 Å、空槽填 (2·rcut, 0, 0) Å(handles_padding),再调图接口。
要在有 deepmd 的环境里运行(openmm_dpa4c,只运行、不装包)。

为了不往生产环境装 flax,进程内绕过三处(不改环境):
  1. 不用 deepmd.jax(要 flax),直接用 dpmodel 的 DPA4EnergyModel,参数 numpy → jax 数组;
  2. dpmodel/array_api.py 的 sigmoid 对 jax 数组会 import deepmd.jax.env → 放替身模块;
  3. edge_transform_output 调 frame_id_from_n_node 不传静态 n_total → 包一层补上 N。
config:{"ckpt": <.pt>, "charge_spin": [0, 1]}。
"""
import sys
import types

import numpy as np

EV_TO_KJ = 96.48533212331002


def to_jax_params(obj, jnp, seen=None):
    """dpmodel 对象树里的 numpy 参数换成 jax 数组(deepmd.jax 用 flax 做的同一件事)。返回个数。"""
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


def load_model(ckpt, jax, jnp, static_n):
    # 绕过 2:sigmoid 的 deepmd.jax.env
    env = types.ModuleType("deepmd.jax.env")
    env.jax, env.jnp = jax, jnp
    sys.modules["deepmd.jax.env"] = env
    from deepmd.pt.utils.serialization import serialize_from_file
    from deepmd.pt_expt.model.dpa4_model import DPA4EnergyModel as PtExptDPA4
    from deepmd.dpmodel.model.dpa4_model import DPA4EnergyModel
    import deepmd.dpmodel.model.edge_transform_output  # noqa: F401
    import deepmd.dpmodel.utils.neighbor_graph.graph as graph

    # 绕过 3:静态 n_total
    orig = graph.frame_id_from_n_node

    def fid(n_node, n_total=None):
        return orig(n_node, static_n if n_total is None else n_total)

    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("deepmd") and getattr(m, "frame_id_from_n_node", None) is orig:
            m.frame_id_from_n_node = fid

    # 绕过 1:dpmodel 实现;pt checkpoint 的 dict 按 pt_expt 的规则规整
    md = serialize_from_file(ckpt)["model"]
    if str(md.get("type", "")).lower() in ("sezm", "dpa4"):
        md = PtExptDPA4._unwrap_pt_sezm_model(md)
    if str(md.get("type", "")).lower() == "sezm_atomic":
        md = PtExptDPA4._normalize_pt_sezm_atomic(md)
    model = DPA4EnergyModel.deserialize(md)
    to_jax_params(model, jnp)
    return model


class DPA4:
    name = "DPA4"
    handles_padding = True  # 空槽占位由本适配器做(与 export_dpa4.py 逐运算相同)

    def __init__(self, model, symbols, charge_spin):
        import jax.numpy as jnp
        self._m = model
        self._rcut_A = float(model.get_rcut())
        self.rcut_nm = self._rcut_A / 10.0
        self._n = len(symbols)
        self._atype = jnp.asarray(self.type_index(symbols), dtype=jnp.int64)
        self._cs = jnp.asarray([charge_spin], dtype=jnp.float64)

    def type_index(self, symbols):
        tm = list(self._m.get_type_map())
        bad = sorted({s for s in symbols if s not in tm})
        if bad:
            raise ValueError(f"dpa4: element(s) {bad} not in model type_map {tm}")
        return [tm.index(s) for s in symbols]

    def with_types(self, t):
        """元素换成运行时的输入 t(type_index 的下标,原子数不变);molink.jaxmlp.batch.MixedBatch(reserve=…) 用。"""
        import copy
        m = copy.copy(self)
        m._atype = t
        return m

    def edge_energy(self, src, dst, vec_nm, mask, g):
        import jax.numpy as jnp
        return jnp.sum(self._graph(src, dst, vec_nm, mask)["energy_redu"]) * EV_TO_KJ

    def edge_energy_atoms(self, src, dst, vec_nm, mask, g):
        """(E, 每原子能量):模型自己的每原子能量(含元素偏置),之和就是 energy_redu。"""
        import jax.numpy as jnp
        out = self._graph(src, dst, vec_nm, mask)
        return jnp.sum(out["energy_redu"]) * EV_TO_KJ, jnp.reshape(out["energy"], (-1,)) * EV_TO_KJ

    def _graph(self, src, dst, vec_nm, mask):
        import jax.numpy as jnp
        vec = vec_nm * 10.0
        vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * self._rcut_A, 0.0, 0.0]))
        return self._m.call_common_lower_graph(self._atype, jnp.array([self._n], dtype=jnp.int64), jnp.stack([src, dst]),
                                              vec, mask, charge_spin=self._cs)


def load(config, symbols):
    import jax
    import jax.numpy as jnp
    if "ckpt" not in config:
        raise ValueError("dpa4: model config needs 'ckpt' (path to the .pt checkpoint)")
    model = load_model(config["ckpt"], jax, jnp, len(symbols))
    return DPA4(model, symbols, [float(x) for x in config.get("charge_spin", (0.0, 1.0))])
