# 二阶导数：Hessian–向量积、混合导数、矩阵自由算子（P22）— 2026-12-24

> 来源：用户 12-24 贴来的整理意见，第三节 P22"二阶微分"，分 P22.1–P22.5；用户 12-24："好的那么继续干"。
> **状态：单元测试通过；接真实插件验收通过（pair_mlp、MACE 的 ML/MM，2080 Ti，jax 求导在 CPU）。jax 在 RTX 4080 上成批算每个方向 0.63 ms（2026-12-25；[结果](../experiments/2026-12-24_hessian/RESULTS.md)）。** 不改 C++，不用重新导出模型。

## 能做什么

| 编号 | 内容 | 入口 |
|---|---|---|
| P22.1 | JAX 模型的 Hv | `molink.jaxmlp.hessian.HessianModel.hvp` |
| P22.2 | 整个 Context 的 Hv：几个模块按权重相加，再加力场 | `molink.forces.hessian.ContextHessian.hvp` |
| P22.3 | 区域模型、链接原子的二阶导数 | 同上，区域模型直接用；区域外的行列是 0 |
| P22.4 | 坐标与全局参数的混合导数 ∂F/∂λ | `want=("force_parameter_derivatives",)`；`ContextHessian.force_parameter_derivative` |
| P22.5 | 批量 Hv、矩阵自由接口 | `hvp` 收多帧、多方向、多组参数；`operator(…)` 给 scipy 的 `eigsh`、`cg` 用 |

## 用法

```python
from molink.jaxmlp.hessian import HessianModel
h = HessianModel("导出目录", batch=16)
Hv = h.hvp(positions, boxes, vectors)["hvp"]          # T×N×3、T×3×3、T×N×3 或 T×V×N×3
A = h.operator(x, box, masses=m)                      # 缺省只取模型作用到的原子
from scipy.sparse.linalg import eigsh
w2 = eigsh(A.linear_operator(), k=6, which="LA")[0]   # ω²（ps⁻²）；波数 = √ω² / (2π·0.0299792458) cm⁻¹

from molink.forces.hessian import ContextHessian      # ML/MM 或别的组合
H = ContextHessian(context, batch=16, step_nm=3e-4)
H.hvp(v); H.operator(atoms, masses).dense(); H.force_parameter_derivative("lam"); print(H.plan_text())
```

单位 kJ/mol/nm²。

## 做法

- 对 ∇E 做一次前向求导，不建矩阵。同一帧的多个方向共用一次能量和梯度的计算。
- 模型按 `meta.json` 重建，在 Python 进程里用 JAX 编译，和按批求值同一套（[设计](DESIGN_2026-12-23_BATCH.md)）。坐标用 float64 参与求导，模型内部精度照导出时的。
- 近邻固定为这一构型截断内的对。有原子对正好跨过截断时，二阶导数本来就可能不连续：例如余弦截断函数在截断处的二阶导数不为 0。
- `make_fn(..., energy_only=True)` 是新加的出口，只返回能量，不用于导出；导出物不变。
- `ContextHessian` 按 force group 分：组里只有 MOLINKForce、且给能量的模块全是 jax_mlp 时用 JAX 求导；其余用力的中心差分。差分步长 `step_nm` 指位移最大的原子移动多少，由调用方给，没有缺省值。mixed 精度下用 3e-4 到 1e-3 nm（见结果）。力场的 LJ、PME 实空间直接截断时，力在截断处有跳变，差分会放大它；要准的话给 LJ 加开关函数，Ewald 容限取小。
- 权重、全局参数取 Context 的当前值，换过模块后自动用新模型。算完恢复坐标、参数和模块内部状态。

## 要注意的

- 要在 GPU 上跑，得用 `openmm_dev_cueq`（原因同按批求值）；`openmm_dev` 里只能用 CPU。
- 含 cuEquivariance 的导出用同一模型的 naive 版求导。
- 约束不参与：这是势能的二阶导数。
- 给 ML 区域单独一个 force group，否则整组都走差分。

## 没做

- 对网络权重的混合导数（训练用）：权重不是导出函数的输入。
- 在 MD 进程里不 import jax 地算 Hv（导出带 Hv 的 `.pjrt`）。
- 虚拟位点（System 里有就报错）、对盒子的二阶导数（弹性常数）。
- `molink run` 里定期算；接 MLPATH、CC-MACE：没有看过它们需要的接口。
