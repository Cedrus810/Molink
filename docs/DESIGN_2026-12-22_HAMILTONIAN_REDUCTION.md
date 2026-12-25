# Hamiltonian 组合与归约层（基底）— 2026-12-22

> **状态：已实施，验收通过（2026-12-22）**，结果 [`experiments/2026-12-22_reduction/RESULTS.md`](../experiments/2026-12-22_reduction/RESULTS.md)。用户 12-22 贴来横向扩展的复核意见（建议先开“通用模块输出与 Hamiltonian 归约层”），随后说："首先呢  你先做你的基底"。
> 范围只有基底。Committee 的阈值触发与构型输出、ML/MM 的局部原子映射、H-DEX 的能量矩阵接口都在它上面另做。

## 1. 现状与要补的

- 各模块的力和能量都在 scatter 一处相加，权重固定为 1（`AbiToolSCuda.cpp` `scatterMultiKernel`）。
- 共享边向量时，各模型的 dE/dvec 先相加、再由一个 `edge_builder` 反向实例汇总成力。所以**没有每个模型各自的力**，算不了力的分歧；只在 scatter 处乘权重也会让能量和力不一致。

## 2. 接口（MOLINKForce，"abi.module"）

| 接口 | 含义 |
|---|---|
| `setModuleWeight(m, w)` | E = Σ w·E_m，F = Σ w·F_m。缺省 1。w = 0 时该模块每步照算，但不进合力 |
| `setModuleWeightParameter(m, name, default)` | 有效权重 = w × Context 参数，运行中可改 |
| `setModuleObserveOnly(m, True)` | 只在 `observe(context)` 时执行，平时不花时间，也不进合力 |
| `addStatistics(name)`、`addStatisticsTerm(s, [模块…])` | 一个 term 的力 = 所列模块的力之和（不乘权重）。每组至少 2 个 term |
| `observe(context)` | 在当前坐标做一次力评估：驱动路径 + 只观测的模块 + 统计 |
| `getStatisticsDeviation(context, s)` | 每原子 σ_i = sqrt( Σ_t ‖F_t,i − F̄_i‖² / M )，N 个 |
| `getStatisticsMeanForces(context, s)` | F̄，3N 个 |
| `getModuleEnergies(context)`、`getModuleForces(context, m)` | 各模块最近一次的原始能量 / 力（未乘权重） |

- 权重不依赖坐标。依赖坐标的权重要另加 E_m·∇w，不能用这套接口。
- dE/dλ 直接由 `getModuleEnergies` 得到：λ 只作权重时，dE/dλ = Σ w_m·E_m（对用到 λ 的模块求和）。λ 同时是进合力的模块自己的参数时（包括 U = λ·E(λ)）还差 w·∂E/∂λ，`parameter_derivative` 报错，不给少一项的值（12-23 修，之前同一模块重名没拦住）；这种情形用 [`molink.forces.states`](DESIGN_2026-12-23_STATES.md)。
- 多 Hamiltonian：U_k = Σ_m W_km·E_m，一次评估得到全部 k（`molink.forces.hamiltonian.energy_matrix`）。模块能量是 NaN / inf 时只影响用到它的 Hamiltonian（12-23 修）。
- 除以 M（不是 M − 1），与复核意见给的公式一致。

## 3. 不变量

1. 全部权重是 1、没有只观测的模块时，走原来的 kernel，结果与以前逐位相同，XML 也逐字不变。
2. `observe()` 不改变轨迹的动力学状态：它等同于 `getState(groups=…)`，积分器随后按 OpenMM 的规则重算力。
3. 平时每步不为统计付费。

## 4. 共享边向量下的权重

- 驱动用的反向实例按权重加梯度：config 里 `grad_weights`、`grad_weight_globals`。
- 算分歧时，每个模型另有一个只观测的反向实例，得到它自己的力。
- 核对：反向实例在契约里自报 `reduce_weight`、`reduce_weight_parameter`，插件与生产者模块的权重比对，不一致就在建 Context 时报错。否则能量和力会对不上而不报错。
- `reduce: once` 只数驱动路径上的消费者。驱动模块不许读只观测模块写的缓冲。

## 5. 验收

| 编号 | 内容 |
|---|---|
| W1 | 权重 1：与旧构建逐位相同；旧模块库照常 |
| W2 | 加权力、能量 = 各模块原始值加权和（原始值已由 ABI v1 与维里的验收核对过） |
| W3 | 三种边共享方式、并发、异步下结果一致；权重写错时拒绝 |
| W4 | σ、F̄ 与 numpy 由各模块力算出的一致 |
| W5 | Verlet 轨迹：中间穿插 `observe()` 与不穿插相同 |
| W6 | 运行中改权重参数立即生效；dE/dλ 与差分一致 |
| W7 | XML 往返；CPU / Reference 平台与 CUDA 一致 |
