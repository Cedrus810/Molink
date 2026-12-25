# 多 Hamiltonian 求值（P8 第一步）— 2026-12-23

> 来源：用户 12-23 贴来的一份复核意见（下面引号里是复核意见的话，不是用户的话；用户没有单独说要做这一项）。P8："多状态批量求值、参数导数、公共项复用、能量矩阵"，建议顺序"先修掉三个归约层问题"再"完整 P8 → P9 SDK → P11 动态模块替换 → P10 多 GPU"。
> 状态与结果：[`experiments/2026-12-23_states/RESULTS.md`](../experiments/2026-12-23_states/RESULTS.md)。只加 Python 层（`molink/forces/states.py`），插件和 ABI 没动。

## 用法

```python
from molink.forces.states import States
s = States(context, [{"lam": 0.0}, {"lam": 0.5}, {"lam": 1.0}], derivatives=["lam"])
r = s.evaluate()                          # 当前坐标:energies(H 个)、derivatives["lam"](H 个)
r = s.evaluate_frames(positions, boxes)   # 按构型后处理:energies 是 T×H
print(s.plan_text())                      # 每一部分怎么算、一个构型评估几次
```

`molink run` 的组合配置（`molink.compose`）：

```yaml
states:
  every: 500                      # 周期或步号表
  states: [{lam: 0.0}, {lam: 0.5}, {lam: 1.0}]
  derivatives: [lam]              # 可选;或 {lam_q: 0.01} 给差分步长
```

输出 `states.csv`：`step, U_0…, dU_dlam_0…`（kJ/mol，下标是状态的序号）。续跑沿用文件里已有的列顺序，列对不上时拒绝。续跑时裁掉恢复点之后的行；改了 `states` 的任何一项会拒绝续跑。同一步上的顺序：report → observe → states → update → save。

- 状态是一组 Context 参数的取值，没写的参数取当前值。算的是整个 System 的势能，不含 PV 项和 β。
- 算完参数恢复原值，不改变轨迹（力能逐位重复时逐位相同；没有共享边向量的 JAX 模型本身两次运行就不逐位相同）。

## 怎么少算

按 force group 分开看：

| 这一组力 | 做法 |
|---|---|
| 不随这些参数变 | 所有状态、所有这样的组合在一起，只评估一次 |
| 只有 MOLINKForce，λ 是模块权重 | 评估一次得到各模块能量 E_m，再算 U_k = Σ_m w_m(λ_k)·E_m |
| λ 在力的表达式或模块内部 | 每个不同的取值评估一次 |

- MOLINKForce 与别的力同组时按最后一行算，结果一样，只是慢。要省就给它单独的 force group。多时间步加 λ 时只能同组（慢力 = λ·(模型 − 区域内 MM)），每个 λ 都要评估一次模型。
- `NonbondedForce` 的倒空间单独成组时，那一组也算它的。
- 查不到参数的力当作随全部参数变：只会多算，不会算错。

## 参数导数

每一部分各取第一种能用的办法，再相加：

1. λ 只作模块权重：解析，Σ 常数因子·E_m。与别的力同组时也一样（2026-12-24），别的力那部分按第 2 条。
2. 用到 λ 的力都登记了 `addEnergyParameterDerivative`：用 OpenMM 的导数。`CustomCVForce`、`ATMForce` 里面的力也要登记，否则 OpenMM 会不报错地少一项，这里不采用。
3. MOLINKForce 登记了 λ、模块自己给 ∂E/∂λ：见 [参数导数](DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)。
4. 其余（`NonbondedForce` 的参数偏移、模块自己的参数、U = λ·E(λ)）：中心差分，步长由调用方给，没有缺省值；没给时报错并点名是哪个力。

## 没做

- MD 里几个状态在 GPU 上一次批量评估（后处理可以按批，见 [按批求值](DESIGN_2026-12-23_BATCH.md)）。
- 同一个 MOLINKForce 里只有一个模块随 λ 变时，其他模块也跟着重算。
- H-DEX 接入（那边别的窗口在做）。
