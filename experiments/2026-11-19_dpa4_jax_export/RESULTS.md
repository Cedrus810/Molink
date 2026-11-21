# DPA4-Mini 经 JAX 导出固定形状 StableHLO 的可行性检查（2026-11-19，181）

依据：`docs/JAX_MLP_DESIGN.md` §4 第 3 步（真实 MLP）的前置。用户原话（2026-11-19）："MLP/DPA4 他们吧。。。 DPA4 结构简单 同意吧。。。 结构 在 /home/ruigengji/OpenMMML-DPA4C"；"/home/ruigengji/OpenMMML-DPA4C 的 意思我把它整个推理逻辑 已经拆干净了  你 想要拼成 jax 推理版本还是 怎么搞 都可以"。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§2 | 结论、绕过的三处、精度 |
| `probe_export.py` 文件头与 `model_e` | 导出的函数签名（第 3 步模块要按它接） |
| `/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_anatomy/README.md` §2–§3 | DPA4 前向结构（用户拆解） |

## 0. 做了什么

- 选的路（Claude 定，用户说"怎么搞 都可以"）：用 deepmd 自带的 dpmodel（array-api）实现，就是 `.pt2` 实际执行的那套代码，按固定形状导出 StableHLO，再走已验收的 `jaxc` → `.pjrt` → `abi.module`。没选 `.pt2` 进 `abi.module`：那要把 libtorch 拉进 MD 进程。
- 接口：deepmd 的图接口 `call_common_lower_graph(atype, n_node, edge_index, edge_vec, edge_mask, charge_spin)`。导出的函数是 `(pos f32/f64[N,3] nm, edge_index i64[2,cap], edge_mask bool[cap], box f64[3,3] nm) -> (E kJ/mol, F kJ/mol/nm)`：边向量在函数里由坐标算（周期体系最小镜像），edge = [src=邻居, dst=中心]，按固定容量补齐 + 掩码；charge/spin 固定 [0, 1]；力 = −∂E/∂pos。
- 环境：`openmm_dpa4c`（生产，只运行，不装不改），jax 0.10.2，`JAX_PLATFORMS=cpu`；checkpoint `/home/ruigengji/MLP/DPA4/DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt`。
- 参照：`/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/{cfg,ref}.npz`（deepmd Python，DPA4-Mini）；噪声尺度取该实验 README 的 rep 列（插件对同一构型重复计算之差）。
- 命令：`JAX_PLATFORMS=cpu OMP_NUM_THREADS=16 …/openmm_dpa4c/bin/python -I probe_export.py --out out --cases edge_in,edge_out,cubic`（`probe.log`，`out/report.json`）；GPU 编译用第 2 步的 `jaxc`（`jaxc_*.log`）。

## 1. 结果

| 构型 | 坐标精度 | 导出 | custom call | \|dE\| kJ/mol | max\|dF\| kJ/mol/nm | max\|F\| | rep 噪声 \|dE\| / max\|dF\| |
|---|---|---|---|---|---|---|---|
| edge_in（2 水，O–O 6 Å − 1e-3） | float64 | 6.1 MB，3.5 s | 无 | 6.7e-5 | 1.4e-3 | 257 | 4.5e-5 / 5.5e-4 |
| edge_in | float32 | 同上 | 无 | 6.1e-5 | 1.8e-2 | 257 | 同上 |
| edge_out（O–O 6 Å + 1e-3） | float64 | 同上 | 无 | 3.1e-5 | 1.3e-3 | 257 | 1.8e-7 / 8.0e-4 |
| edge_out | float32 | 同上 | 无 | 2.1e-5 | 1.4e-2 | 257 | 同上 |
| cubic（水盒 1.5 nm，306 原子，周期） | float64 | 6.1 MB，2.7 s | 无（改用解析求逆后） | 5.9e-4 | 1.2e-2 | 1.49e4 | 5.4e-4 / 4.7e-3 |
| cubic | float32 | 同上 | 无 | 3.6e-3 | 3.4e-2 | 1.49e4 | 同上 |

- **导出可行**：形状全固定，没有动态维；模型本身不产生 custom call。第一版周期构型多出 `cusolver_getrf_ffi`、`cu_lu_pivots_to_permutation`，来自我在函数里写的 `jnp.linalg.inv(box)`，改为 3×3 解析逆后消失。
- **GPU 编译可行**：`jaxc`（PJRT 0.114，2080 Ti）编译 cubic float32 用 10.6 s，`.pjrt` 5.4 MB；edge_in 7.2 s，5.4 MB。**没在 GPU 上运行**（这是第 3 步）。
- **精度**：坐标 float64 时，与 deepmd 参照之差约为 rep 噪声的 1–3 倍。坐标 float32（`abi.h` 约定）时力误差大约 10 倍（cubic 3.4e-2 vs 噪声 4.7e-3，相对 max\|F\| 是 2.3e-6）。
- 补齐假边（64 条，mask=0）对结果的影响在 rep 噪声量级内（cubic max\|dF\| 2.8e-3）。

## 2. 为了不装包，在探针进程里绕过的三处（都没改环境；第 3 步要正式处理）

1. `deepmd.jax`（deepmd 的 JAX 后端）要 flax，`openmm_dpa4c` 里没有 → 不用它，直接用 dpmodel 的 `DPA4EnergyModel`，把 182 个 numpy 参数数组换成 jax 数组（`to_jax_params`）。pt checkpoint 的 dict 按 pt_expt 的 `_unwrap_pt_sezm_model` / `_normalize_pt_sezm_atomic` 规整。
2. `dpmodel/array_api.py` 的 sigmoid 对 jax 数组会 `from deepmd.jax.env import jax`（又牵出 flax）→ 进程内放一个只含 `jax` / `jnp` 的替身模块 `sys.modules["deepmd.jax.env"]`。
3. `dpmodel/model/edge_transform_output.py` 调 `frame_id_from_n_node(n_node)` 不传静态 `n_total`，jit 下 `int()` 失败（该函数文档要求 export 时传静态值）→ 进程内包一层，补上当前构型的原子数。

## 3. 与设计稿不同 / 没做

- **与设计稿不同**：设计稿 §3.1 要求"参数作为输入缓冲，而不是常量烤进图里"。这次参数作为常量嵌在图里（6 MB 里大部分是它），换权重要重新导出。原因：dpmodel 对象的参数是属性，改成函数输入需要重写参数传递，先验证可行性。
- 只测了 DPA4-Mini、charge/spin [0, 1]、三个构型；没测三斜盒（参照里有）、MD 后构型。
- 没在 GPU 上执行、没计时、没接 `neighbor_pairs`。

## 未确认（Claude 推断）

- float32 坐标带来的力误差（约 10 倍 rep 噪声）是坐标舍入（nm 量级坐标的 float32 相对精度约 6e-8）经过 DPA4 的力常数放大，未单独验证。
- JAX 路径没有 PyTorch 路径的 deepmd Triton 融合 kernel，GPU 上大概率比 `.pt2`（`DP_TRITON_INFER=2`）慢；未测。
