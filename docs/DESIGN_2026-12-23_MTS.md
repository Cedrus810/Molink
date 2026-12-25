# 多时间步：贵的模型隔几步算一次（P20 第一步）— 2026-12-23

> 来源：用户 12-23 贴来的复核意见，P20"多时间步执行"。
> **状态：单元测试通过，TYK2 上测过速度（2026-12-23）；接进 `molink run`（2026-12-24，2080 Ti 端到端跑过，[结果](../experiments/2026-12-24_mts_run/RESULTS.md)）。** 不依赖当天新编译的 C++。

## 做法

模型直接当慢力不行：里面有键振动，隔几步算一次会不稳定。所以拆成：

- 快力：完整的 MM，区域内部也在，每个内步都算。
- 慢力："模型 − 区域内 MM"，只剩两种势的差，每 n 个内步算一次。

合起来仍是通常的 ML/MM 势。前提是两种势差得不离谱：模型允许、而 MM 能量极高的构型（如原子靠得太近）里，快慢两组靠很大的力互相抵消，隔步算会发散。积分器用 OpenMM 自带的 `MTSIntegrator` / `MTSLangevinIntegrator`；MOLINKForce 本来就会跳过没轮到的力组。

## 用法

```yaml
system_patches:
  - {op: subtract_region_mm, atoms: [...], force_group: 5}      # 不要再写 mask_region_bonded / add_nonbonded_exclusions
components:
  - {id: lig, manifest: jax_mlp, instance: {…, force_group: 5}}
mts: {slow: [5], every: 2, step_ps: 0.002, temperature: 300, friction: 1.0}   # 不写 temperature、friction = 恒能量
schedule: {report: 500, save: 12500}                                          # 按外步
```

`molink run` 用上面这份配置，driver 不要再给 `integrator`（两边都给会报错）。自己写脚本时：

```python
it = molink.mts.integrator(system, slow=[5], every=2, step_ps=0.002, temperature=300, friction=1.0)
```

- 力都加进 System 之后再建积分器。漏分的力组不会有：除 `slow` 外全部算快力。
- 积分器的一步是一个外步（`every × step_ps`），report、save 的步号按外步数。
- `molink run` 在补丁做完、组件都挂上之后才建积分器，再建 Context；driver 自己给积分器的旧用法不变（那时力组还不全，不能用来做多时间步）。
- 开跑时打印每个力组有哪些力、一个外步算几次；这份清单连同内步长、频率、恒温参数写进 `identity.json`，续跑时有一项变了就拒绝，原输出不动。
- `energies.csv` 多一列 `inner_step`（只有多时间步的运行有），`time_ps` 是物理时间；`run.json` 有 `mts` 一节。`--total-steps`、`schedule`、`states.every` 等步号都按外步。
- 模型和它的区域 MM 扣除项不同频时只提示、不拦：总势照样对，只是没有收益或容易发散。
- 与 λ 一起用（MM → ML/MM 的自由能，2026-12-24）：`subtract_region_mm` 加 `parameter: lam`，模型写 `weight: {parameter: lam, default: 0}`，两边同一个名字。慢力 = λ·(模型 − 区域内 MM)，快力在每个 λ 都是完整的 MM，总势与 `switch_region_mm` 的写法相同。`molink fe prepare` 会把两处的初值一起换成各窗口的 λ。漏写 `parameter` 时减去的是整份区域内 MM，势就不对了。
- 实际求值次数（隔 2 步）：CUDA 上每个外步慢力 1 次、快力 2 次；Reference 平台换力组后不留旧的力，快力每个外步多算 1 次。

## 实测（TYK2–ejm_31，5090，2026-12-23）

| | 每 2 fs 耗时 | ns/天 |
|---|---|---|
| 纯 MM | 0.166 ms | 1040 |
| ML/MM，Verlet | 0.465 ms | 372 |
| ML/MM，隔 1 步（只看分组的开销） | 0.581 ms | 297 |
| ML/MM，隔 2 步（模型每 4 fs 一次） | 0.387 ms | 447 |
| ML/MM，隔 3 步（每 6 fs 一次） | 坐标变 NaN | — |

- 拆开后的总力与通常的 ML/MM 相同。隔 2 步快 20%；4 ps 里没有发散，漂移与 Verlet 同一水平，更长的见下面 1 ns。隔 4 步没跑到。
- 收益小于按耗时相减的推算（0.31 ms），因为两个力组要分开各算一遍。
- 原始输出 `experiments/2026-12-23_tyk2_fe/out/mts_fulda.txt`。
- 1 ns NVE（3090，两个起点，2026-12-24）：隔 2 步稳定，漂移 −1.57 / −1.59 kJ/mol/ps，常规 ML/MM −1.37 / −1.36，纯 MM −1.34 / −1.36；墙钟是常规 ML/MM 的约 70%。[结果](../experiments/2026-12-24_mts_run/RESULTS.md)

- 恒压（2080 Ti，二肽，100 ps，2026-12-25）：密度 0.9844 ± 0.0017，常规 ML/MM 0.9863 ± 0.0014 g/mL，在误差内。4080 上 TYK2 隔 2 步 251 ns/天，常规 174，快 44%。[结果](../experiments/2026-12-25_mts_npt/RESULTS.md)

## 没做

- 更长的恒温、恒压采样；别的体系。
