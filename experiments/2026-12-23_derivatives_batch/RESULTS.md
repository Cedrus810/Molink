# 参数导数、按批求值，与两处复核问题 — 2026-12-23

设计：[参数导数](../../docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)、[按批求值](../../docs/DESIGN_2026-12-23_BATCH.md)。181（2080 Ti），插件与 jax_mlp `20261223b`，edge_builder `20261222r`。5090 没测。

**结论：两处问题已修；模块自己给的 dU/dλ 与差分一致；按批求值与逐帧一致，ML/MM 多状态快 3 倍。**

## 复核指出的两处（都复现过，再修）

| 问题 | 修法 | 验收 |
|---|---|---|
| 续跑时 `derivatives` 的键换了顺序，`states.csv` 的表头被换、旧数值没换 | 续跑沿用文件里的列顺序；列对不上时拒绝续跑，不改任何文件 | `out/run.txt`：40 步 + 换顺序续跑到 60 步，与连续跑同表头，差 ≤ 2.3e-13 |
| 替换只观测的模块时没试算，无穷大能量也被接受 | 被换的模块、或读它输出的模块是只观测的，再用 `observe()` 试算一次，查能量和力 | `out/replace.txt`：CUDA 与 Reference 都拒绝并换回旧模块；正常的能换上 |

## 参数导数（`check.py deriv`，`out/deriv.txt`）

两个 JAX 模型、306 原子；λ 同时是一个模型的参数和另一个的权重，另有一个非线性参数和一个纯权重。

| 检查 | 结果 |
|---|---|
| 与能量差分比，四种共享 / 并发方式 | 差 ≤ 5.9e-4（数值 197，差分本身的误差 0.49） |
| OpenMM 的 `getState(getParameterDerivatives=True)`，XML 往返后，要求了异步 | 相对差 ≤ 4e-16 |
| 4 个状态、2 个导数的耗时 | 模块自己给 4.8–7.0 ms，差分 17.6–29.7 ms |
| SDK 模板模块（`out/sdk.txt`） | CUDA、Reference 各 20 项通过 |

## 按批求值（`check.py batch`，`out/batch.txt`；`split.py`，`out/split.txt`）

| 体系 | 逐帧 | 批 16 | 批 64 |
|---|---|---|---|
| 水中二肽 ML/MM（MACE 22 原子，共 2269 原子），11 个状态 + 导数 | 2.52 ms/帧 | 1.06 | 0.85 |
| 两个 pair_mlp，306 原子，4 个状态 + 导数 | 7.73 ms/帧 | 3.96 | 没测 |

能量差 ≤ 2.2e-3 kJ/mol（逐帧重算自己的跳动 1.5e-3）；导数相对差 ≤ 2e-9。

只看 MACE 的能量：批 1 是 1.91 ms/帧，批 64 是 0.30，批 256 是 0.23；MM 部分 0.23 ms/帧。

## 旧验收在新构建上

归约层 45 项、模块替换 48 项、`molink run` 的 states 3 项全部通过（`out/old_*.txt`）。MOLINK 测试 425 passed（`out/pytest_*.txt`；之后 `States` 加了权重缓存，`tests/test_states.py` 重跑 16 passed）。
