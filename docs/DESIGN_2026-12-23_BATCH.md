# 按批算很多构型（P13 第一步）— 2026-12-23

> 来源：同 [参数导数](DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)。复核意见："批量构型执行：多帧、多体系、多状态 GPU 批量求值"，用于"轨迹重计算、批量势能评估、模型集成验证和多状态能量计算"。
> 结果：[`experiments/2026-12-23_derivatives_batch/RESULTS.md`](../experiments/2026-12-23_derivatives_batch/RESULTS.md)。

## 用法

```python
from molink.jaxmlp.batch import BatchModel
b = BatchModel("导出目录", batch=64)
r = b.evaluate(positions, boxes, want=("energy", "forces"))       # T×N×3、T×3×3
r = b.evaluate(positions, boxes, states=[[0.0], [0.5], [1.0]])     # S 组全局参数:energy 是 T×S

from molink.forces.states import States
r = States(context, states, ["lam"], batch=64).evaluate_frames(positions, boxes)   # ML/MM:模型按批,MM 逐帧
```

混合体系（原子数、元素、盒子都可以不同）：

```python
from molink.jaxmlp.batch import MixedBatch
m = MixedBatch("导出目录", [["O","H","H"], ["C","H","H","H","H"]], batch=16)   # 每个体系的元素
r = m.evaluate([x0, x1], [h0, h1], want=("energy", "forces"))      # energy 是 T×K,forces 每个体系一份
```

体系拼成一张互不相连的图，能量按体系加总每原子能量，所以模型要按边、给得出每原子能量（pair_mlp、MACE、DPA4 都行，后者没测）。只用导出目录里的模型与参数。体系的组成变了要重新编译，除非留了位（2026-12-23，2080 Ti 验收通过，[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）：

```python
m = MixedBatch("导出目录", 第一组, batch=16, reserve={"atoms": 400, "systems": 16})
m.evaluate(…); m.set_systems(第二组); m.evaluate(…)      # 第二次不编译
```

- 元素、每个原子属于哪个体系、原子对都成了运行时的输入，数组按上限补齐。多出来的占位原子不和任何原子成对，也不计入任何体系的能量。
- 适配器要有 `with_types(t)`：返回一份元素换成输入 `t` 的自己。pair_mlp、MACE、DPA4 都加了。
- 放不下时上限放大到 1.2 倍，编一次；边数等容量不够时也会各编一次。
- 每次都按上限的原子数算，`reserve` 留得越大越慢。

- 坐标、盒子可以带单位；换过模块后自动用新模型（见 [模块身份](DESIGN_2026-12-23_MODULE_LIFECYCLE.md)）。
- 模型按导出目录的 `meta.json` 重建，在进程里用 JAX 编译，不用 `.pjrt`；任何一种导出形式、区域模型都行。
- 近邻在 GPU 上逐帧挑（区域模型只看区域内的原子），见下节。容量不够时自动放大，不丢边。
- 含 cuEquivariance 的导出用同一个模型的 naive 版。
- `States(batch=…)` 只对"自己单独一个 force group、给能量的模块全是 jax_mlp"的 MOLINKForce 生效，其余照旧。

## 近邻（稀疏近邻，2026-12-23；2080 Ti 验收通过）

代码 `molink/jaxmlp/neighbors.py`，`BatchModel` 与 `MixedBatch` 共用。两种挑法给出的边表逐位相同（同一个判定，都按 (i, j) 排序）：

- `all`：看全部原子对。小体系用。
- `cells`：原子按元胞号排序，每个原子只看周围 27 个元胞；中间量约 原子数 × 每个元胞的槽数，不再是原子数的平方。

默认在第一批构型上按候选对数选：27 × 原子数 × 每个元胞的槽数 < 全部对数时用 `cells`。要指定就传 `neighbors="all"` / `"cells"`。

- 元胞宽度 ≥ 截断 + 4 × float32 精度 × 最大坐标（边的判定用 float32 坐标相减，留出舍入）。
- 元胞个数逐帧跟着盒子变，NPT 轨迹不会因此重编译。只有边数容量、元胞槽数不够时才放大重编译。
- 斜盒子、窄盒子（某个方向只有 1、2 个元胞）、没折回盒子的坐标、非周期都按这一条路径处理。
- 大体系的显存这时由模型本身决定，`batch` 要相应取小。

## 要注意的

- **`openmm_dev` 里不能用 GPU 跑**：那里的 jax 0.10.2 与 CUDA 插件 0.11.1 不兼容，会用 CPU（结果对，慢）。在 `openmm_dev_cueq` 里跑，例子 `experiments/2026-12-23_derivatives_batch/run_gpu.sh`。
- `batch=1` 比原来的逐个算慢，批要取大。批的上限是显存：22 原子的 MACE 连力一起算，批 256 在 2080 Ti（11 GB）上放不下，64 可以。

## 没做

- `BatchModel` 换元素不重编（只有 `MixedBatch` 做了）。
- 稀疏近邻的显存占用没量（速度见[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）。
- MM 部分按批算。
- 不 import jax 的批量执行（导出带批的 `.pjrt`）。
