# 多模型集成（committee）— 2026-12-22

> **状态：已实施，验收通过（2026-12-22，180）**，结果 [`experiments/2026-12-22_committee/RESULTS.md`](../experiments/2026-12-22_committee/RESULTS.md)。
> 用户 12-22："好的 我们 继续 开工往下做啊？"（没有点名做这一项，是本窗口接着归约层往下选的）。建在[归约层](DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)上；主动学习的策略（挑哪些去算 DFT、何时重训）不在这里。

## 用法（`molink.compose` 配置）

```yaml
components:            # 同一 force_group 里两个以上 jax_mlp
  - {id: a, manifest: jax_mlp, instance: {model_dirs: [...], force_group: 1}}
  - {id: b, manifest: jax_mlp, instance: {model_dirs: [...], force_group: 1}}
committee:
  every: 100                          # 每 100 步看一次；也可以给步号表
  drive: mean                         # 缺省：每个模型权重 1/M，用平均力跑；weights = 用各组件自己的 weight / observe_only
  select: {metric: max, above: 80.0}  # 可选；没有缺省阈值，不写就只记录
```

`molink run` 的输出：

- `deviation.csv`：每次每项统计一行，力分歧的 rms 和 max、最大分歧的原子、各模型能量、是否选中，最后一列是统计名（12-23 加）。
- `selected/frame_<步号>.npz`：选中的构型，含坐标、盒子、每原子分歧、平均力、各模型能量。用 `molink.forces.committee.load_selected(输出目录)` 读。同一步选中几项统计时，各项的键前加 `group<force group>/<统计名>/`（12-23 之前只有 `group<g>/`，同组的几项会互相覆盖）。
- 续跑时，恢复点之后的行和构型先裁掉；改了 `committee` 的任何一项会拒绝续跑。

自己写循环时用 `molink.forces.committee.Watcher`。

## 约定

- 分歧 σ_i = sqrt( Σ_t ‖F_t,i − F̄_i‖² / M )，kJ/mol/nm。max 取最大的 σ_i，rms 是 σ_i 的均方根。
- 同一步上的顺序：report → observe → update → save。
- 模型来自不同训练集时，各模型的能量零点不同，`energy_std` 没有意义，只看力分歧。
- 写输出之前再查一次模块状态，只观测的模型边容量溢出时不会写出错的结果。
- `observe` 事件只有 `molink run` 的组合作业认识；SegmentRunner / SidecarRunner 遇到它会报错。
