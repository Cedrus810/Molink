# 真实 JAX 模型的维里与每原子能量 — 2026-12-22

用户 12-22："好的 让我们继续"。之前只有探针模块能给这两个量（`experiments/2026-12-22_abi_v1/RESULTS.md`）。

**结论：pair_mlp、DPA4、MACE 都能给维里和每原子能量，180（2080 Ti）和 host-b（5090）上全部通过。不带新选项的导出逐字不变。**

## 用法

1. 导出时加 `--quantities virial,atom_energies`（维里要求 `--periodic`），旧模型要重新导出并编译。
2. 配置里写 `report_virial` / `report_atom_energies: true`（`jax_mlp` 入口，或 `molink.compose` 的 `execution`）。模型没导出这个量时，建 Context 报错并说明怎么导出。
3. 读数用 `molink.forces.quantities.virial(context)` / `atom_energies(context)`；`molink run` 每次 report 往 `virial.csv` 写一行，续跑接着写。

维里是分数坐标固定时的 ∂E/∂h（kJ/mol/nm，h 的行是盒矢量），柯西应力 = hᵀ(∂E/∂h)/V。只含 MOLINKForce 里的模块，不含 System 的其他力。

## 做法

边向量加一个值为 0 的形变 `d + (stop_grad(d)·h⁻¹)·δh`，对 δh 求导。能量和力的算式不变。

## 验收（180，`out/*_180.txt`）

| 模型（306 原子，长方盒） | 维里：GPU 对 CPU | 维里：对能量五点差分 | 原子能量之和 − 总能量（kJ/mol） |
|---|---|---|---|
| pair_mlp | 6.6e-8 | 4.1e-6 | 0 |
| DPA4 | 4.3e-7 | 5.2e-5 | −7.5e-9 |
| MACE（naive 卷积） | 1.0e-6 | 6.1e-4 | 2.3e-3（总能量 −2.0e7） |

- 差分列取两个步长（0.001、0.003 nm）中较好的一个。
- 两个 pair 模型，三种接法（各自边表、共享边向量、再加并发）：都等于单个模型的 2 倍（力 2e-7，维里 5e-16）。
- 不要求这两个量时，能量和力逐位相同；没有这两个量的旧导出会被拒绝。
- `molink run`（`run_check.py`，两个 pair 模型，80 步）：40 步中断后续跑与连续跑的 `virial.csv` 差 4.8e-16；最后一行与同一 checkpoint 新建 Context 的读数差 1.2e-16。
- 默认导出与 12-16 的 `model.mlir` 逐字相同：pair_mlp 三种边形式和 DPA4（`export.sh same`、`export.sh dpa4`）。
- 三斜盒：只有 pair_mlp 在 CPU 上做了差分（`tests/test_jaxmlp_export.py`）。

## 5090（host-b，`run_fulda.sh`，`out/fulda_*.txt`）

用户 12-22："host-b 如果现在空 你就去跑一下"。验收项同上，全部通过：维里 GPU 对 CPU 为 pair_mlp 6.6e-8、DPA4 4.8e-7、MACE（cuEquivariance 版，参照是同权重 naive 版的 CPU 结果）9.5e-7；对差分 4.1e-6、7.3e-5、5.9e-4。

每步耗时（`step_time.py`：单模型、306 原子、Verlet、mixed；三轮，每轮是 5 段的中位数，ms/步）：

| 模型 | 旧导出 | 带量的导出，不要量 | 带量的导出，要量 |
|---|---|---|---|
| pair_mlp | 0.145 / 0.146 / 0.202 | 0.214 / 0.205 / 0.298 | 0.218 / 0.205 / 0.304 |
| DPA4 | 4.982 / 4.995 / 5.000 | 5.048 / 5.057 / 5.056 | 5.053 / 5.062 / 5.064 |
| MACE cueq | 1.784 / 1.790 / 1.789 | 1.837 / 1.839 / 1.840 | 1.844 / 1.846 / 1.886 |

- 每步多约 0.05–0.07 ms：DPA4 +1.3%，MACE +3%，pair_mlp +41%（第三轮三种都慢，看前两轮）。
- 开销来自导出本身，配置里不打开也一样要付。不需要这两个量的作业继续用旧导出。

`SegmentRunner` 现在也写 `timings.json`，只在 MOLINKForce 开了计时才写。

## 没测

- 用这个维里做控压。

构建：`build/jax_mlp-20261222v`、`build/edge_builder-20261222v`（要配套用），插件仍是 `df-20261222f`。

全量测试（代码定稿后）：MOLINK 369 passed（`tests/full_0{0..3}.log`，分四组跑）。
