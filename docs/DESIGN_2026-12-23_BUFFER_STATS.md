# 中间量的 GPU 统计（P15 第一步）— 2026-12-23

> **状态：2080 Ti 验收通过（2026-12-23），[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)。** 来源：12-23 第二份复核意见列出的"中间量订阅、GPU 统计归约、异步输出"。

## 做法

一个只观测的 C ABI 模块 `sdk/modules/buffer_stats/`，读模块图里的任意一块共享缓冲，在 GPU 上累积个数、和、平方和、最小、最大，可选直方图。插件和 ABI 都不用改：

- 订阅 = 把缓冲列进模块的 `inputs`。
- 平时每步不执行，只在 `MOLINKForce.observe()` 时取一个样本。
- 结果放在模块内部状态里（ABI minor 3），读的时候才拷回主机。
- 续跑：`molink run` 本来就把模块状态和恢复点一起存，统计接着累积。

## 用法

```python
from molink.forces import buffer_stats
from molink.forces.hamiltonian import observe

instance["modules"].append(buffer_stats.module("…/libmolink_buffer_stats.so", "evec", "float64", rows=E, components=3, norm=True,
                                               count_buffer="ecount", edge_set="edges", histogram={"min": 0, "max": 0.6, "bins": 60}))
for _ in range(1000):
    integrator.step(100)
    observe(context)
r = buffer_stats.read(context)["evec"]      # 边长的均值、标准差、最小、最大、直方图
```

编译：`scripts/build_all.sh <tag> buffer_stats`。

组合配置里直接写（库路径取 `execution.buffer_stats_library` 或环境变量 `MOLINK_BUFFER_STATS_LIB`）：

```yaml
buffer_stats:
  every: 100                      # 或步号表
  items:
    - {of: edge_lengths, histogram: {min: 0, max: 0.6, bins: 60}}     # nm
    - {of: edge_gradients, component: mace}                           # |dE/dr_ij|，kJ/mol/nm，未乘权重
```

- 要共享边向量：`edge_sharing: auto` 时只考虑 `vectors`，模型要有 `shared_vec` 导出。
- `molink run` 按 `every` 取样，每次存恢复点时把到这一步为止的统计整份写进 `buffer_stats.json`。
- 和多模型集成（`committee`）一起用时两者共用一张步号表：一次 `observe()` 会执行全部只观测的模块。写得不同会报错，`every` 可以省略。
- 换模型（`replace`）时的试算不进统计；换之前和之后的样本累积在一起。
- 模型从更大的边表里自己挑边时，没挑中的边梯度是 0，也计入 `edge_gradients`。

## 约定

- 一个构型是一个样本。坐标与上次逐位相同时，新值替换上一个样本，不另加：OpenMM 扩大邻居表时会把同一构型重算一遍，第一遍的边表不全。
- 求和次序固定，结果不随线程调度变。
- 直方图的区间是 [min, max)，区间外的另记 `below`、`above`；不是有限数的值另记 `nonfinite`，不进其他统计。
- `edge_set` 写上后，插件核对数据与边数来自同一张边表。生产者容量不够、丢了边时，提交前检查会报错。
- 续跑时缓冲、分量或直方图设置变了会拒绝读回旧统计。

## 没做

- 逐样本的时间序列和后台写盘。
