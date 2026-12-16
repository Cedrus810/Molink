# KERNELCRAFT 力区域作为 molink.forces 入口 `kernelcraft_region`（2026-12-16）

用户 2026-12-15："我们今天和明天主要工作是增加功能"；2026-12-16："继续做就行了"。

## 做了什么

- 清单 `molink/forces/manifests/kernelcraft_region.yaml`：force_provider，adapter `openmm_force`，builder
  `molink.forces.entries.kernelcraft_region:build`。side_effects 不写，按契约 §3.1 降为 opaque（同 jax_mlp / dpa4_deepmd）。
- builder `molink/forces/entries/kernelcraft_region.py`：实例里的 KERNELCRAFT 算子列表 → spec → 校验（error 级报 `ValueError`，
  带 KC-Pxxx 码）→ `force_region.export` → 写计划 → 建 `MOLINKForce("abi.module")`，同时加全局参数和表（`addTable`，表名与
  计划的 `table:<name>` 槽对应），并注册提交检查。
  实例键：`operators`、`base_dir`、`plan_file`、`fuse`、`globals_map`、`globals`、`tables`、`module`（或环境变量
  `MOLINK_KC_MODULE`）、`force_group`。
- 单元测试 `tests/test_forces_kernelcraft.py`：6 passed（清单校验、周期 / 非周期导出、坏算子报错、表序号、缺模块报错）。

## 端到端（kasuga01，2080 Ti，GPU 空闲 0 %；`run_k01.sh`，冒烟，不可续跑）

体系：8 粒子链（只有键，非周期，CUDA mixed）。driver 是 `driver.py`，实例由 `make_inputs.py` 生成。实例里有三个算子：

| 名字 | 算子 | 内容 |
|---|---|---|
| pull | `cv_bias` distance(0, 7) harmonic | κ 500，at 1.5，at 绑全局参数 `pull_at` |
| rmsd | `cv_rmsd_bias` | 8 粒子对直线参考结构，κ 200，at 0 |
| tab | `cv_table_bias` angle(1, 2, 3) | 1D 非周期表，[1.5, 3.14]，20 节点 |

输出 `k01_20261216T020816/`。

**① `check.py`（经 `molink.forces.attach` 接入，对 oracle）**

判据：|dE| ≤ 1e-10·max(|E|, 1)；max|dF| ≤ 1e-6·max|F|，这是 float32 位置下 GPU 力相对 oracle 的余量，实测约 16 倍。

| 检查点 | E（kJ/mol） | \|dE\| | max\|dF\| | max\|F\| | 结果 |
|---|---|---|---|---|---|
| 初态 | 20.191882170134 | 0 | 2.14e-6 | 140 | PASS |
| `setParameter("pull_at", 1.2)` | 85.390406458414 | 0 | 6.42e-6 | 287 | PASS |
| `setTableValues` 换表 + `updateParametersInContext` | 85.478326573156 | 0 | 6.42e-6 | 287 | PASS |
| Langevin 500 步后 | 3.625720523640 | 2.2e-15 | 8.9e-7 | 19.1 | PASS |

换表时要用 `molinkforce.MOLINKForce.cast(system.getForce(i))`，因为 `getForce` 返回的是基类 `openmm.Force`。第一次运行
（`k01_20261216T020613/`）没做这一步，在换表处报 `AttributeError`，前两个检查点 PASS。

**② `molink run`**

先 `--total-steps 1000`，再 `--total-steps 2000 --resume`。两段都在 CUDA 上跑完，第二段日志为 "resuming … at step 1000"。
`energies.csv` 记到第 2000 步，总能量 57.5676（第 50 步）→ 57.5699（第 2000 步）。
两段的 ms/步分别是 4.39 和 2.29，含启动开销，只是冒烟，不当计时。
