# Hamiltonian 组合与归约层（基底）— 2026-12-22

用户 12-22："首先呢  你先做你的基底"。设计 `docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md`。

**结论：模块可以带权重、可以只观测不驱动，几个模型的力分歧能在 GPU 上算。平时每步没有额外开销。180（2080 Ti）和 host-b（5090）上验收全部通过。**

## 能做什么

- `weight`：E、F、维里、每原子能量都按权重相加；可以是负数，也可以绑一个 Context 参数在运行中改。
- `observe_only`：模型只在 `observe(context)` 时评估，不参与动力学。
- `statistics`：每原子力分歧、平均力、最大分歧的原子。
- `molink.forces.hamiltonian`：`observe`、`energy_matrix`（一次评估得到多个 Hamiltonian 的能量）、`parameter_derivative`（dE/dλ）。
- `module_graph` 和 `molink.compose`（组件的 `weight` / `observe_only`，`execution.statistics`）都能写。

权重不能依赖坐标。

## 验收（`check.py`，`out/check_{180,host-b}.txt`）

| 内容 | 结果 |
|---|---|
| 加权力 = 各模块原始力的加权和 | 差 ≤ 1.5 个定点单位（2^-32 kJ/mol/nm）；开并发、异步逐位相同 |
| 权重 0 的模块输出 inf | 不影响合力 |
| 分歧、平均力对 numpy | 1.9e-16 |
| 两个 pair_mlp，三种边共享方式 × 是否并发 | 加权力、分歧与单独运行的两个模型差 ≤ 6e-7（float32 噪声） |
| Verlet 400 步，每 10 步 `observe()` 一次 | 轨迹与不调用时逐位相同 |
| 运行中改 λ；dE/dλ | 下一次评估生效；与差分一致 |
| XML 往返、Reference 平台 | 通过 |
| 权重与反向汇总不一致、驱动模块读只观测的缓冲等 | 建 Context 之前或当时拒绝 |

- 不用新功能时与旧构建（`20261222f`）对照（`dump.py`）：探针各例的力、能量、200 步轨迹和 XML 逐位相同。JAX 模型差 1e-7 量级，旧构建自己跑两次也差这么多。
- ABI v1 旧验收（`v1_check.py`）：25 项通过，1 项不符。那一项期待 jax_mlp "没有声明维里"的旧报错，维里做完后改成报"这份模型没带维里导出"，仍然是拒绝。

## 耗时（`timing.py`，两个 pair_mlp、306 原子、共享边向量，ms）

| | 旧构建每步 | 新构建每步 | 带权重和统计，每步 | 一次 `observe()`（含读回） |
|---|---|---|---|---|
| 2080 Ti | 1.153–1.157 | 1.155–1.156 | 1.156 | 1.38 |
| 5090 | 0.331 | 0.331 | 0.331 | 0.46 |

只观测的模型不占平时的时间，只占 `observe()` 的时间。

## 没测

DPA4、MACE 上的权重与分歧；KERNELCRAFT 模块带权重；`molink run` 里定期调用 `observe()`（属于 Committee，还没做）。

## 构建与测试

插件 `projects/openmm-kokkos/build/df-20261222r`，`build/edge_builder-20261222r`；jax_mlp 不变（`20261222v`）。
MOLINK 380 passed，HamiltonianIR 305 passed（`tests/`）。
