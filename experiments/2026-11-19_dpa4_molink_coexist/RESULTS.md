# DeepmdForce（OpenMMML-DPA4C）与 MOLINKForce 同一进程、同一 Context（2026-11-19，181 + fulda）

用户原话（2026-11-19）："那么 就是直接给人家直接接molink 里面也是可以的"；"先这么走。 openmm_dpa4c 就是 openmm_dev 克隆出来的分支"；"直接 fulda跑"。
目的：确认"直接接他们的插件"（契约 `adapter.type: openmm_force`）的前提：两个插件能装进同一进程、在同一个 Context 里各自算对。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§2 | 能共存；DeepmdForce 在共存 Context 里结果变化（未解决） |

## 0. 做法

- `coexist.py`，`run.sh`（181）；fulda 由 `experiments/2026-11-19_dpa4_fulda/run_fulda.sh` 第 5 步调用。环境 `openmm_dpa4c`（只运行）；`PYTHONPATH` = OpenMMML-DPA4C `build/python` + MOLINK np 构建的 python。
- 体系：phaseA 的 MD 后构型（306 原子水，立方 1.5 nm），mixed。force group：0 = 参数全 0 的 NonbondedForce（cutoff 0.6 nm，给 MOLINK 邻居表用），1 = MOLINKForce(jax_dpa4)，2 = DeepmdForce（`.pt2` 2 档）。三个 Context：只有 DeepmdForce / 只有 jax_dpa4（含 NonbondedForce）/ 两者都有。
- 181：jax_dpa4 用 2080 Ti 导出（DEFAULT，Turing 无 TF32），DeepmdForce 用原 sm_75 `.pt2`；fulda：jax_dpa4 用 `models_hp`（highest），DeepmdForce 用 fulda 冻结的 sm_120 `.pt2`。shim 开 / 关各一次。

## 1. 结果：能共存

- 同一进程装载两个插件（`libOpenMMMOLINKCuda.so` + `openmm_nativeml`）、同一 Context 里两个力都算、动力学 100 步能量有限：181 与 fulda、shim 开与关，四次全部正常（`shim.log`、`noshim.log`；fulda 的 `coexist_*.log`）。
- jax_dpa4 在共存 Context 里与单独时之差：max\|dF\| 1.8e-3 – 2.9e-3，在它自己的重复计算噪声内（1.7e-3 – 2.4e-3）。

## 2. DeepmdForce 在共存 Context 里结果变了：已查清，不是插件的问题

现象（四种情况都复现）：

| 机器 / shim | DeepmdForce 单独：vs 参照 max\|dF\| | 共存 Context：vs 参照 max\|dF\| | 单独 vs 共存 max\|dF\| | 重复计算噪声 |
|---|---|---|---|---|
| 181 shim | 2.1e-3 | 5.5e-2 | 5.6e-2 | 1.6e-3 – 1.9e-3 |
| 181 无 shim | 1.8e-3 | 5.5e-2 | 5.6e-2 | 1.7e-3 – 2.3e-3 |
| fulda shim | 2.0e-3 | 5.4e-2 | 5.5e-2 | 1.7e-3 – 2.0e-3 |
| fulda 无 shim | 2.9e-3 | 5.4e-2 | 5.5e-2 | 2.2e-3 – 2.4e-3 |

### 2.1 排查（用户 2026-11-19："可以先查清楚"；181，`diag.py`、`diag_roundtrip.py`）

只差一个因素的 Context，比 DeepmdForce 那组（md 构型）：

| Context | mixed：vs 参照 max\|dF\| | double | single |
|---|---|---|---|
| A 只有 DeepmdForce | 2.0e-3 | 2.2e-3 | 3.4e-2 |
| B + 零参数 NonbondedForce（CutoffPeriodic 0.6） | **5.4e-2** | 2.1e-3 | 5.4e-2 |
| B5 同上，cutoff 0.5 | **5.4e-2** | — | — |
| N + 零参数 NonbondedForce（NoCutoff） | 2.1e-3 | 2.2e-3 | 3.4e-2 |
| C + MOLINKForce(jax_probe，不用邻居表) | 2.1e-3 | — | — |
| D 原共存 Context（B + MOLINKForce jax_dpa4） | **5.5e-2** | — | — |

（`diag_181.log`、`diag_181_double.log`、`diag_181_single.log`）→ 与 MOLINK 无关；只要有带 cutoff 的 NonbondedForce、且是 mixed / single 就出现。

再看 B 里 OpenMM 实际持有的坐标（`diag_roundtrip_181.log`，mixed）：
- 读回坐标与输入之差最大 5.96e-8 nm；r < 0.6 nm 的 12822 对原子，最小镜像间距之差最大 1.25e-7 nm（= 坐标约 1 nm 时 float32 的舍入量级）。
- 只有 DeepmdForce 的 Context 在**读回的坐标**上求力，与 B 之差 2.3e-3（重复噪声 1.9e-3）；在**原输入坐标**上求力，与 B 之差 5.6e-2。

**结论（有能区分对错的检查）**：DeepmdForce 对它拿到的坐标算得是对的。差别来自 OpenMM：有 cutoff 邻居表时（mixed），它持有的坐标相对 `setPositions` 的输入被舍入到 float32 量级（约 1e-7 nm），DPA4 的力对坐标很敏感，于是用原输入坐标算的参照就差了约 5.5e-2 kJ/mol/nm（相对 max\|F\| 约 1e-5）。这是单点对照的口径问题，不是 DeepmdForce 或 MOLINK 的错；"直接接 DeepmdForce"不受影响。

## 未确认（Claude 推断）

- OpenMM 在哪一步丢了 mixed 的修正项（`setPositions` 还是带 cutoff 时的原子重排 / 折回），没读 OpenMM 源码。
- 动力学里这点舍入（约 1e-7 nm，远小于每步位移约 1e-4 nm）对轨迹没有实际影响；没专门验证。
- 以后做单点对照，参照应当在 OpenMM 读回的坐标上算（phaseA 的 md 构型就是这么来的，所以当时只差 2.6e-3）。
