"""MACE(ScaleShiftMACE,RealAgnostic[Residual]InteractionBlock)的 JAX + cuequivariance 实现,molink.jaxmlp 按边适配器。
由 experiments/2026-12-03_mace_jax/mace_cueq.py 迁入(2026-12-22,D2;计算部分逐字相同,那份留着给旧脚本用)。
用法:python -m molink.jaxmlp.export --model molink.jaxmlp.models.mace:load --model-config cfg.json --custom-call-lib cueq
      (--capacity C --pair-capacity C2 | --shared-edges / --shared-vec --pair-capacity E) …;在装了 cuequivariance 的环境里跑
      (openmm_dev_cueq)。权重由 molink.jaxmlp.models.mace_extract 从 mace-torch 模型取。运行脚本必设
      CUEQUIVARIANCE_OPS_U1D_ALGOS=4(molink.jaxmlp.vendor 缺了会提示)。

权重与各算子的 cue.SegmentedPolynomial 由 mace_extract.py 从 mace 的 cueq 版 torch 模型(layout ir_mul)取出,
所以布局、权重排列与 mace 的 cueq 路径一致;前向逐步照 mace/modules/models.py、blocks.py(mace 0.3.16)。
节点特征全程是扁平的 ir_mul。球谐照 e3nn(normalize = True,component 归一化;mul = 1,两种布局相同)。

单位:适配器接口 nm、kJ/mol;模型内部 Å、eV。E = Σ E0[元素](float64 常数)+ Σ_节点 (scale·(r0 + r1) + shift)。
config:
  dir        mace_extract.py 的输出目录(polys.pkl、weights.npz、config.json)
  dtype      "float32" | "float64"(模型计算精度;E0 求和总是 float64)
  conv       "uniform_1d" | "naive"   conv_tp(通道式张量积 + 散射求和)
  sc         "uniform_1d" | "naive"   symmetric contraction
  pair_radial  false(默认,行为同 2026-12-04 版)| "concat" | "index"(2026-12-07 加)
             径向基、包络与径向 MLP 只依赖距离,i→j 与 j→i 相同。打开后只在前一半边上算,两个方向共用:
             "concat" 把径向 MLP 输出拼成两份;"index" 不拼,conv_tp 按下标 e mod P 取。
             依赖 molink.jaxmlp.export.make_fn 的边表排列:前 P 条 = 各对的一个方向,后 P 条 = 同顺序的反方向
             (vec 取负、mask 相同)。只在 edge_energy 里生效;直接调 forward 时要显式给 n_pairs。
reference_adapter():同 dir、同 dtype,conv / sc 都用 naive(不含 custom_call)。
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

_ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
             "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe").split()
EV_TO_KJMOL = 96.48533212331002  # 1 eV = 96.485 332 123 kJ/mol(CODATA 2018:e·N_A/1000)


def e3nn_sh_l3(u, jnp):
    """e3nn _spherical_harmonics(lmax = 3) + component 归一化;u 为单位向量 (E, 3),输出 (E, 16)。"""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    # 常数一律用 Python float(弱类型):np.float64 标量在 x64 下会把 FP32 数组提升成 FP64
    s3, s5 = float(np.sqrt(3.0)), float(np.sqrt(5.0))
    sh20 = s3 * x * z
    sh21 = s3 * x * y
    y2 = y * y
    x2z2 = x * x + z * z
    sh22 = y2 - 0.5 * x2z2
    sh23 = s3 * y * z
    sh24 = s3 / 2.0 * (z * z - x * x)
    sh30 = float(np.sqrt(5.0 / 6.0)) * (sh20 * z + sh24 * x)
    sh31 = s5 * sh20 * y
    sh32 = float(np.sqrt(3.0 / 8.0)) * (4.0 * y2 - x2z2) * x
    sh33 = 0.5 * y * (2.0 * y2 - 3.0 * x2z2)
    sh34 = float(np.sqrt(3.0 / 8.0)) * z * (4.0 * y2 - x2z2)
    sh35 = s5 * sh24 * y
    sh36 = float(np.sqrt(5.0 / 6.0)) * (sh24 * z - sh20 * x)
    one = jnp.ones_like(x)
    cols = [one, x, y, z, sh20, sh21, sh22, sh23, sh24, sh30, sh31, sh32, sh33, sh34, sh35, sh36]
    norm = [1.0] + [s3] * 3 + [s5] * 5 + [float(np.sqrt(7.0))] * 7
    return jnp.stack([c * n for c, n in zip(cols, norm)], axis=-1)


class MaceCueq:
    handles_padding = True

    def __init__(self, config: dict, symbols):
        import jax.numpy as jnp
        self.config = dict(config)
        d = self.config["dir"]
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        with open(os.path.join(d, "polys.pkl"), "rb") as f:
            self.polys = pickle.load(f)
        self.dtype = {"float32": jnp.float32, "float64": jnp.float64}[self.config.get("dtype", "float32")]
        self.conv_method = self.config.get("conv", "uniform_1d")
        self.sc_method = self.config.get("sc", "uniform_1d")
        self.pair_radial = self.config.get("pair_radial", False)
        assert self.pair_radial in (False, "concat", "index"), self.pair_radial
        with np.load(os.path.join(d, "weights.npz")) as w:
            self.w = {k: jnp.asarray(w[k], self.dtype) for k in w.files}
        self.name = "mace_cueq:" + os.path.basename(os.path.normpath(d))
        self.r_max = float(self.cfg["r_max"])  # Å
        self.rcut_nm = self.r_max / 10.0
        self.symbols = list(symbols)
        t = self.type_index(symbols)
        self._t = jnp.asarray(t, jnp.int32)
        self._onehot = jnp.asarray(np.eye(len(self.cfg["atomic_numbers"]))[t], self.dtype)
        e0 = np.asarray(self.cfg["atomic_energies_eV"], np.float64)
        self._e0_kj = float(e0[t].sum()) * EV_TO_KJMOL  # float64 常数
        self._e0_atoms_kj = np.asarray(e0[t], np.float64) * EV_TO_KJMOL
        r = self.cfg["radial"]
        assert r["type"] == "BesselBasis" and not r["has_distance_transform"] and r["apply_cutoff"]
        assert self.cfg["sh"] == {"lmax": 3, "normalize": True, "normalization": "component"}

    # --- 元素 ---
    def type_index(self, symbols):
        Z = {sym: i + 1 for i, sym in enumerate(_ELEMENTS)}
        zs = self.cfg["atomic_numbers"]
        bad = sorted({s for s in symbols if Z.get(s) not in zs})
        if bad:
            raise ValueError(f"mace_cueq: element(s) {bad} not in model ({zs})")
        return [zs.index(Z[s]) for s in symbols]

    def with_types(self, t):
        """元素换成运行时的输入 t(type_index 的下标,原子数不变);molink.jaxmlp.batch.MixedBatch(reserve=…) 用。"""
        import copy
        import jax.numpy as jnp
        m, e0 = copy.copy(self), jnp.asarray(np.asarray(self.cfg["atomic_energies_eV"], np.float64))
        m._t = t.astype(jnp.int32)
        m._onehot = jnp.eye(len(self.cfg["atomic_numbers"]), dtype=self.dtype)[t]
        m._e0_atoms_kj = e0[t] * EV_TO_KJMOL
        m._e0_kj = jnp.sum(m._e0_atoms_kj)
        return m

    def reference_adapter(self):
        return MaceCueq({**self.config, "conv": "naive", "sc": "naive"}, self.symbols)

    # --- 算子 ---
    def _sp(self, name, inputs, out_rows, indices=None, method="naive"):
        import jax
        import cuequivariance_jax as cuex
        poly = self.polys[name]
        [y] = cuex.segmented_polynomial(
            poly, inputs, [jax.ShapeDtypeStruct((out_rows, poly.outputs[0].size), self.dtype)],
            indices, method=method, math_dtype=self.dtype, name=f"mace_{name.replace('.', '_')}")
        return y

    def _linear(self, name, x):
        return self._sp(name, [self.w[name], x], x.shape[0])

    def _fc(self, i, x):
        import jax
        for j, layer in enumerate(self.cfg["interactions"][i]["fc"]):
            W = self.w[f"int{i}.fc{j}"]
            if layer["act"] is not None:
                x = x @ (W / float(np.sqrt(layer["h_in"] * layer["var_in"])))
                x = layer["act"] * jax.nn.silu(x) * float(np.sqrt(layer["var_out"]))
            else:
                x = x @ (W / float(np.sqrt(layer["h_in"] * layer["var_in"] / layer["var_out"])))
        return x

    # --- 前向 ---
    def forward(self, sender, receiver, vec_A, mask, n_pairs=None):
        """vec_A = pos[receiver] − pos[sender](Å,mace 的约定);返回 (相互作用能 eV, 中间量 dict)。
        n_pairs = P 时(须同时 pair_radial 打开):边 e 与 e + P 是同一对的两个方向,径向部分只算前 P 条。"""
        import jax
        import jax.numpy as jnp
        dt, n = self.dtype, self._onehot.shape[0]
        rmax = self.r_max
        vec = jnp.where(mask[:, None], vec_A.astype(dt), jnp.array([2.0 * rmax, 0.0, 0.0], dt))
        r = jnp.sqrt(jnp.sum(vec * vec, axis=-1))
        sh = e3nn_sh_l3(vec / r[:, None], jnp)
        n_edges = vec.shape[0]
        if n_pairs is not None:
            assert self.pair_radial and n_edges == 2 * n_pairs, (self.pair_radial, n_edges, n_pairs)
            r, mask = r[:n_pairs], mask[:n_pairs]  # 后一半的 r 与前一半逐位相同(vec 只差符号)
        rc = self.cfg["radial"]
        bw = jnp.asarray(rc["bessel_weights"], dt)
        radial = rc["prefactor"] * jnp.sin(bw[None, :] * r[:, None]) / r[:, None]
        p, u = rc["p"], r / rmax
        env = (1.0 - (p + 1.0) * (p + 2.0) / 2.0 * u ** p + p * (p + 2.0) * u ** (p + 1)
               - p * (p + 1.0) / 2.0 * u ** (p + 2)) * (r < rmax)
        edge_feats = radial * (env * mask)[:, None]
        mid = {"sh": sh, "radial": edge_feats if n_pairs is None else jnp.concatenate([edge_feats, edge_feats])}
        tpw_idx = None
        if n_pairs is not None and self.pair_radial == "index":
            tpw_idx = jnp.arange(n_edges, dtype=sender.dtype) % n_pairs

        attrs = self._onehot
        h = self._linear("node_embedding", attrs)
        mid["node_embedding"] = h
        feats = []
        for i, icfg in enumerate(self.cfg["interactions"]):
            k = f"int{i}"
            residual = icfg["type"] == "RealAgnosticResidualInteractionBlock"
            sc = self._sp(f"{k}.skip_tp", [self.w[f"{k}.skip_tp"], h, attrs], n) if residual else None
            hu = self._linear(f"{k}.linear_up", h)
            tpw = self._fc(i, edge_feats)
            if n_pairs is not None and self.pair_radial == "concat":
                tpw = jnp.concatenate([tpw, tpw])
            msg = self._sp(f"{k}.conv_tp", [tpw, hu, sh], n, indices=[tpw_idx, sender, None, receiver],
                           method=self.conv_method)
            msg = self._linear(f"{k}.linear", msg) / icfg["avg_num_neighbors"]
            if not residual:
                msg = self._sp(f"{k}.skip_tp", [self.w[f"{k}.skip_tp"], msg, attrs], n)
            mid[f"{k}.out0"] = msg
            if sc is not None:
                mid[f"{k}.out1"] = sc
            x = self._sp(f"prod{i}.sc", [self.w[f"prod{i}.sc"], msg], n, indices=[self._t, None, None],
                         method=self.sc_method)
            x = self._linear(f"prod{i}.linear", x)
            if icfg["use_sc"] and sc is not None:
                x = x + sc
            mid[f"prod{i}"] = x
            feats.append(x)
            h = x
        r0 = self._linear("readout0.linear", feats[0])
        a = self._linear("readout1.linear_1", feats[1])
        r1 = self._linear("readout1.linear_2", self.cfg["readout1_act"] * jax.nn.silu(a))
        mid["readout0"], mid["readout1"] = r0, r1
        node_e = self.cfg["scale"] * (r0[:, 0] + r1[:, 0]) + self.cfg["shift"]
        bad = {k: str(v.dtype) for k, v in mid.items() if v.dtype != dt}
        if bad or node_e.dtype != dt:  # 防止 FP32 模型里混进 FP64 计算(2026-12-03 nsys 发现过)
            raise TypeError(f"mace_cueq: intermediates not in {jnp.dtype(dt).name}: {bad}, node_e {node_e.dtype}")
        mid["node_energy"] = node_e
        return jnp.sum(node_e), mid

    def edge_energy(self, src, dst, vec_nm, mask, g):
        """molink 约定:src = 邻居、dst = 中心、vec_nm = x[src] − x[dst]。mace:sender = src、receiver = dst、
        vec = x[receiver] − x[sender] = −vec_nm。返回 kJ/mol(float64)。"""
        import jax.numpy as jnp
        n_pairs = vec_nm.shape[0] // 2 if self.pair_radial else None
        e_inter, _ = self.forward(src, dst, -10.0 * vec_nm, mask, n_pairs)
        return self._e0_kj + e_inter.astype(jnp.float64) * EV_TO_KJMOL

    def edge_energy_atoms(self, src, dst, vec_nm, mask, g):
        """(E, 每原子能量):原子的 e0 加它的节点能量。"""
        import jax.numpy as jnp
        n_pairs = vec_nm.shape[0] // 2 if self.pair_radial else None
        e_inter, mid = self.forward(src, dst, -10.0 * vec_nm, mask, n_pairs)
        return (self._e0_kj + e_inter.astype(jnp.float64) * EV_TO_KJMOL,
                jnp.asarray(self._e0_atoms_kj) + mid["node_energy"].astype(jnp.float64) * EV_TO_KJMOL)


def load(config, symbols):
    return MaceCueq(config, symbols)
