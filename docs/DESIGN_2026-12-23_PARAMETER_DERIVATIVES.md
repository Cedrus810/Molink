# 模块自己给参数导数（P12 第一步）— 2026-12-23

> 来源：用户 12-23 贴来的第二份复核意见（引号里是复核意见的话，不是用户的话）："通用参数微分接口：模块原生 dE/dλ、参数梯度、导数归约"，建议"先修这两个新问题，然后开展 P12、P13"。
> 结果：[`experiments/2026-12-23_derivatives_batch/RESULTS.md`](../experiments/2026-12-23_derivatives_batch/RESULTS.md)。需要插件 `df-20261223b`、jax_mlp `20261223b`。

## 用法

```python
f.addEnergyParameterDerivative("lam")     # 建 Context 之前;与 OpenMM 各力的同名方法一样
context.getState(getParameterDerivatives=True).getEnergyParameterDerivatives()["lam"]
f.getModuleParameterDerivatives(context, m)   # 模块 m 的 ∂E/∂g,按它的全局参数顺序,不乘权重
```

- JAX 模型：适配器声明 `globals`，导出时加 `--quantities parameter_derivatives`。与力在同一次反向求导里得到。
- `jax_mlp` 与 `module_graph` 的实例：`derivatives: [lam]`。
- 组合配置的 `states`：`derivatives` 里的参数，用到它的模型的每份导出都带 `parameter_derivatives` 时自动登记；否则照旧按差分步长算。
- 自己写的模块：能力里 `parameter_derivatives = true`，往 `b.parameter_derivatives`（G 个 float64）写满。`molink sdk new` 的模板已带，`molink sdk check` 会与能量差分比。

## 算的是什么

dU/dλ = Σ_m w_m·∂E_m/∂λ + Σ_m (∂w_m/∂λ)·E_m，只算进合力的模块；λ 可以同时是几个模块的参数和权重。

- ABI minor 2 加了可选输出 `parameter_derivatives`，只有 Force 要时才绑定。旧模块库照常运行。
- λ 是模块自己的参数、而模块没声明这个输出时，建 Context 报错并点名模块。只作权重的 λ 不要求。
- 系数为 0 的项跳过，所以权重为 0 的模块能量是 inf 也不影响。
- CUDA 上在汇总力之后加进 OpenMM 的参数导数缓冲，不等 host。那块缓冲别的力也在写，所以登记了导数时不用异步执行；结果相同。
- XML 版本 6，只在登记了导数时写。

## 顺带修的

`molink.jaxmlp.export`：模型有两个以上全局参数时一直导不出来（donate 的位置按参数个数算错）。

## 没做

- 对模型权重（网络参数）的梯度。
- DPA4、MACE 适配器没有全局参数，所以没有可求导的参数；要先在适配器里定义 λ 怎么进模型。
