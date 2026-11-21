# JAX MLP 第 3 步：DPA4-Mini（JAX 导出 + PJRT）接 abi.module，真 OpenMM 冒烟（2026-11-19，183，2080 Ti）

依据：`docs/JAX_MLP_DESIGN.md` §4.4、第 3 步；用户 2026-11-19 对第 3 步计划答"安排 。。。。 dpa4  对照组 是有  dpa4 的环境 的 你知道十八"（同意计划，含"溢出时报错停下"）。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§3 | 结果；与对照组的差距和原因 |
| `sdk/examples/jax_dpa4/export_dpa4.py` 文件头 | 导出函数签名、三处绕法 |
| `sdk/examples/jax_dpa4/jax_dpa4_module.cpp` 文件头 | 每步做什么、溢出检查 |

## 0. 做了什么

| 部分 | 文件 |
|---|---|
| 导出（openmm_dpa4c，CPU） | `sdk/examples/jax_dpa4/export_dpa4.py`：dpmodel DPA4 + 图接口；输入 positions、neighbor_pairs 前 C 对、(起点, 对数, 绑定容量)、box；无序对在图里展开成双向边，按 r < 6 Å 与对数加掩码；forces / energy / 溢出标记三个输出 donate；可选 CPU float32 参照 |
| 模块 | `sdk/examples/jax_dpa4/jax_dpa4_module.cpp`（复用 `jax_probe` 的 `pjrt_util.h`、`jaxc`）：每步把 neighbor_pairs / counts / box 拷进模块缓冲，再按第 2 步的排序做法执行；溢出标记异步读回，置位就报错（用户同意的检查） |
| 验收脚本 | `sdk/examples/jax_dpa4/test_jax_dpa4_openmm.py`（single / nve / timing）；`run_181.sh`（181/183 通用；本次在 183 上跑） |
| 对照组 | `control_deepmdforce.py`：OpenMMML-DPA4C 的 `DeepmdForce`（`build/python`，按原样使用），`.pt2` 2 档产物，`openmm_dpa4c` |

- 模型：`model_water2`（6 原子，非周期，容量 15）、`model_cubic_all`（306，周期，容量 46665 = 全部原子对）、`model_triclinic_all`（333，周期，容量 55278）；`export_all.log`。`.pjrt` 在 183 上用 `jaxc` 编：7–13 s，各约 5.4 MB。
- 体系：phaseA 的构型（`OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks`）；另加一个参数全 0 的 `NonbondedForce`（cutoff 0.6 nm）让 OpenMM 建邻居表；`addNeighborList("dpa4", 全部原子, [], 0.6)`；primary-context shim 开；插件 `build/np-20261110T155946`。
- 机器：原计划 181，但 181 的 GPU 上有另一个窗口的基准（PID 1257545，`afir_mc`，85 %，4.2 GB），没去抢，改在 183（GPU 0 %、4 MiB、无计算进程；CPU load 约 12/40）。每次跑前单独查过。

## 1. 结果

### 单点（`single_all_183.log`；判据 Claude 拟定：GPU 与参照之差 ≤ 2 × max(同一导出 CPU float32 与参照之差, rep)）

| 构型 | 精度 | GPU vs deepmd 参照 \|dE\| / max\|dF\| | GPU vs 同一导出 CPU f32 | CPU f32 vs 参照 | rep 噪声 | max\|F\| | 判 |
|---|---|---|---|---|---|---|---|
| edge_in（2 水） | mixed | 1.4e-5 / 1.8e-2 | 1.0e-5 / 1.1e-3 | 3.1e-6 / 1.8e-2 | 4.5e-5 / 5.5e-4 | 257 | PASS |
| edge_out | mixed | 1.5e-5 / 1.4e-2 | 2.7e-5 / 1.7e-3 | 1.2e-5 / 1.4e-2 | 1.8e-7 / 8.0e-4 | 257 | PASS |
| cubic（306，周期） | mixed | 2.4e-3 / 5.8e-2 | 1.4e-3 / 5.7e-2 | 3.8e-3 / 3.4e-2 | 5.4e-4 / 4.7e-3 | 1.49e4 | PASS |
| triclinic（333） | mixed | 1.2e-3 / 5.7e-2 | 1.4e-3 / 6.6e-2 | 2.5e-3 / 3.5e-2 | 8.4e-4 / 4.1e-3 | 1.59e4 | PASS |
| md（306，MD 后） | mixed | 4.2e-4 / 5.5e-2 | 5.7e-4 / 5.4e-2 | 1.5e-4 / 3.3e-2 | 同 cubic | 4.88e3 | PASS |
| cubic | double | 3.0e-3 / 2.9e-2 | 8.2e-4 / 1.2e-2 | 同上 | 同上 | 1.49e4 | PASS |

- 6/6 PASS。周期构型的力误差相对 max\|F\| 约 4e-6，是 rep 噪声的 10 倍出头，来源是 `abi.h` 的 float32 坐标（同一导出在 CPU 上 float32 坐标已经有 3.4e-2）。
- 对照组 `DeepmdForce` 在 md 构型上：\|dE\| 5.2e-4、max\|dF\| 2.6e-3（`control_183.log`）。
- OpenMM 给的对数远多于截断内的对数：cubic 37978 对（截断内 12486），triclinic 42754（13352），md 37524（12669）。原因是 OpenMM 的表按 32 原子块加 padding 给出超集，这么小的盒子里接近全部原子对，所以容量只能取全部原子对。

### NVE（`nve_183.log`、`nve_dt0.5_183.npz`）

起点、初速与 phaseA 的 NVE 相同（MD 后构型，300 K，seed 2026），Verlet 0.5 fs，mixed，只有 jax_dpa4，4000 步 = 2 ps，每 10 步记一次。

| | 本次（jax_dpa4，2 ps） | phaseA（DeepmdForce，10 ps，同 dt） |
|---|---|---|
| 总能量标准差 | 0.885 kJ/mol | 0.905 kJ/mol |
| 线性漂移斜率 | −0.43 kJ/mol/ps（前 1 ps −0.93，后 1 ps +0.10） | −0.093 kJ/mol/ps |
| 平均动能 | 1866 kJ/mol | 1895 kJ/mol |
| NaN / 崩溃 | 无 | 无 |

波动与 phaseA 同量级；2 ps 的斜率两半符号都不同，噪声大，不能与 10 ps 的斜率直接比。没做 dt 缩放对照。

### 计时（同卡 183，306 原子，Verlet 0.5 fs，mixed，预热 20 步后 100 步）

| | ms/步 |
|---|---|
| jax_dpa4（JAX 导出 + PJRT，容量 46665 对 = 93330 条边槽，实际 r<6 Å 约 2.5 万条） | **72.2**（`timing_all_183.log`） |
| DeepmdForce（libdeepmd，`.pt2` 2 档，deepmd Triton kernel） | **14.3**（`control_183.log`） |

jax_dpa4 约慢 5 倍。NVE 里含每 10 步一次能量查询是 79.5 ms/步。

## 2. 溢出检查

本次所有运行中对数都没超过容量（容量取全部原子对，不可能超）；检查本身没有被触发过，**报错路径没测**。

## 3. 慢在哪（未测，推断见下）

- 边槽浪费：容量按全部原子对，图里算的是 93330 条边，其中约 2.5 万条有效，其余是掩码掉的。
- JAX 路径没有 `.pt2` 那边的 deepmd Triton 融合 kernel（2 档比 0 档快 39–50%，`OpenMMML-DPA4C/DPA4_Integration_Plan.md` §2.1）。

## 未确认（Claude 推断）

- 在图里先按掩码把有效边压实到一个较小的固定长度（cumsum + scatter，超出就置溢出标记），DPA4 只算有效边，可能把 72 ms 降到接近 1/3。没做，没测。
- 周期构型 mixed 的力误差（5.8e-2）比 double（2.9e-2）大，两者送进模块的都是 float32 坐标；差别可能来自 OpenMM mixed 下坐标本身（posq float + 修正）转 float32 的方式，没查。
