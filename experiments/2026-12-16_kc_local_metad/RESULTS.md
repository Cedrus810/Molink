# kernelcraft_region 本地 MetaD 经 `molink run` 运行（2026-12-16）

用户 2026-12-16："继续做就行了"（12-15："我们今天和明天主要工作是增加功能"）。

## 做了什么

- `molink/runtime/local_methods.py`（新文件）：force_provider 的 builder 可以登记在 MD 进程里运行的方法（`register` / `take`）。
  方法接口为 `start(context, outdir, step, state, report)`、`boundary(context, step)`、`state()`。
- `molink/cli.py` 的 force_provider 路径（备份 `cli.py.bak_20261216`）：
  - attach 之后取走登记的方法；
  - 每段写完 energies.csv 那一行、写 checkpoint 之前调 `boundary`；
  - 方法状态存进 `local_<step>.npz`，state.json 记文件名；续跑时读回交给 `start`；
  - 旧的 `local_*.npz` 跟旧 checkpoint 一起删。
  - 没有登记方法时行为不变。
- `molink/forces/entries/kernelcraft_metad.py`（新文件）`TableMetaD`：实例键 `metad`，对应
  `cv_table_bias` / `cv_torsion_table_bias` 的某张表。
  - 参数：pace、height、sigma，可选 bias_factor + temperature（well-tempered）。
  - 在 step % pace == 0 的边界沉积：用 KERNELCRAFT oracle 从 Context 位置算 CV（float64），把高斯加到网格节点上
    （周期轴取最小镜像），再用 table_spline 拟合，`setTableValues` + `updateParametersInContext`。
  - V(s) 用当前样条求值，与 kernel 一致，非周期轴按 kernel 截断。
  - 每次沉积在 `metad_<table>.csv`（类似 HILLS）里记一行；续跑时删掉续跑步之后的行。
  - 网格从 0 开始。
- `kernelcraft_region.py` builder（备份 `.bak_20261216`）读 `metad`，登记 `TableMetaD`。
- 单元测试 `tests/test_kernelcraft_metad.py`：5 passed。不用 GPU，覆盖：山丘位置、2D 朝向、周期折回、well-tempered 高度、
  续跑恢复与 HILLS 截断、配置报错。
- MOLINK 全量回归：278 passed。

## 端到端（kasuga01 2080 Ti，GPU 空闲；`run_k01.sh`，冒烟）

体系：8 粒子链，LangevinMiddle 300 K，CUDA mixed + DeterministicForces，每段 50 步（`driver.py`）。
表：2D `cv_table_bias`，距离 0–7 ∈ [0.6, 1.9] nm × 角度 (2, 3, 4) ∈ [1.0, 3.1] rad，25 × 25，非周期。
MetaD 设置：每 100 步沉积，高 0.8 kJ/mol，σ = (0.05 nm, 0.1 rad)，γ = 6（`make_inputs.py`）。
输出 `k01_20261216T021423/`。

**① `check_metad.py`：GPU 表是否等于宿主网格**

在第 1、5、20 次沉积之后，用 GPU group 1 的能量 / 力对 oracle `cv_table_bias`（系数 = 方法当前的系数）。判据同入口实验。

| 山丘数 | E（kJ/mol） | \|dE\| | max\|dF\| | max\|F\| | 结果 |
|---|---|---|---|---|---|
| 1 | 0.789858204545 | 0 | 2.4e-8 | 0.959 | PASS |
| 5 | 0.781533198899 | 3.3e-16 | 3.0e-8 | 0.63 | PASS |
| 20 | 1.105999048214 | 0 | 4.3e-7 | 22 | PASS |

HILLS 有 20 行。高度在 0.766–0.8 之间：well-tempered 只在已有偏置处降低高度。

**② `molink run` 续跑：`compare_resume.py`**

连续跑 3000 步（run_a），对比先跑 1500 步、再用同一 `--out` 续跑到 3000 步（run_b）：

| 比较项 | 结果 |
|---|---|
| energies.csv（60 行） | 逐字节相同 |
| metad_fes.csv（30 行） | 逐字节相同 |
| `local_3000.npz` 的 V、n | 逐位相同 |

**PASS**。各段的 ms/步含启动开销，只是冒烟，不当计时。
