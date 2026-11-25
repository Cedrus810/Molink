# M-D 第二段第一批算子：二面角 + cos / sin（`cv_torsion_bias`）示范（2026-11-23，180 RTX 2080 Ti；构建 181 只用 CPU）

用户 2026-11-23："molink 做"二面角 + cos / sin"示范"（之前对"先停还是示范"未答；openmm-es-62 曾把用户对它说的"可以"理解成先停，已更正）。
上位设计 `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` §4 第二段（把 openmm-ES 的 CV 定义做成 KERNELCRAFT 算子，每项有 oracle）、§8；代码基础 `experiments/2026-11-22_md2_foundation/`。
物理定义：openmm-ES `docs/physics_contract.md` §1（torsion：(−π, π]，PLUMED TORSION 符号）、§1.6（trig：s = c·f(n·(φ − x0))）、§2（harmonic：½κd²，周期量 d 折回）。

## 0. 改了什么

改动前快照在 `src_before/`（不做 git 操作，对照用）。

| 文件（`compiler/kernelcraft/` 下） | 改动 |
|---|---|
| `backends/cuda/kernels/cv.cu` | `k_cv_torsion` / `kc_cv_torsion_bias`：单线程；φ 由 b0 = x1−x0、b1 = x2−x1、b2 = x3−x2（各最小镜像）算；梯度用 Blondel–Karplus 形式（先在纯 Python 里对有限差分核对过，`grad_check.py`） |
| `backends/cuda/kernels/templates.cuh`、`templates.cu` | `TorsionBias` 批量模板（一个 CV 一个线程，一次发射）；`kc_tpl_torsion_batch`；kernel_info id 9、microbench kind 9；实例化清单加 `batch:cv_torsion_bias` |
| `backends/cuda/kc_api.h`、`kernels/executor.cu`、`kernels/kc_runtime.cu` | op 码 16 / 17（单算子 / 批量）；ABI 11 → **12**（只新增） |
| `backends/cuda/binding_table.py` | ABI 12、op 码、签名、KERNELS_PER_*、`DBL_LAYOUT`（k、at 可绑全局参数） |
| `api/operators_registry.py`、`frontends/validate.py` | `cv_torsion_bias`：参数 atoms（4 个互异原子，P108）、func ∈ {none, cos, sin}、n、x0、c、k、at；可 batch；成本族 torsion；共享项 builtin |
| `operators/oracle/cv.py`、`__init__.py` | numpy 参照：能量解析，**力用复数步长求导**（不与 kernel 共享公式，无减法误差） |
| `runtime/executor.py`、`lowering/templates.py`、`lowering/memory.py` | 单算子与批量的 lowering、打包（`pack_torsion`、`torsion_dbls`）、槽角色 |
| `analysis/cost.py` | 成本族 torsion（microbench 9）；常数表缺某族标定时：按合法性默认融合、预测记为不完整（D5 据此自跑） |
| `analysis/cse.py` | 共享项 `torsion`（4 原子 + pbc，反向 4 元组规范到同一键）：φ / cos φ / sin φ 共用同一个二面角 |
| `tests/md/test_torsion.py`（新）、`tests/frontend/test_register_operator.py` | 10 项新测试；派生集合测试加上新算子 |
| `molink_module/`（源码未改） | 用 ABI 12 kernel 重编 `build/kc_module-abi12` |

构建（181 只用 CPU）：`build/kernelcraft-abi12/sm_{75,86,89,120}`（/opt/cuda nvcc 13.4）、`build/kc_module-abi12`（openmm_dev nvcc + conda 编译器）。ABI 10、11 两套目录不动。

### 施工中改过的两处（都在冒烟里发现）

1. **双精度 cos / sin 带 40 字节栈帧**：第一版 kernel 调 `cos` / `sin`，`cudaFuncGetAttributes` 报 local 40 字节，cost model 把有 spill 的 lowering 判为不可行（`test_calibration_sane` 失败）。
   用 `cuobjdump --dump-resource-usage` 单独编小 kernel 核对：`cos` / `sin` 各 STACK 40（大参数的参数归约），`atan2`、`floor` 为 0（`scratch/t.cu`）。
   改法：cos(nφ)、sin(nφ) 由 cos φ = X/R、sin φ = Y/R 连乘 n 次得到；c 与 x0 合成主机预算的 A = c·cos(n·x0)、B = c·sin(n·x0)；kernel 不再调三角函数。改后 STACK 0、LOCAL 0。数学上与原式恒等（c·cos(nφ − nx0) = A·cos nφ + B·sin nφ）。
2. **oracle 的有限差分判据没有依据**：第一版 oracle 用中心有限差分（h = 1e-6 nm），测试判据 1e-6；近共线构型上 FD 截断误差到 3e-4，测试失败。改为复数步长求导，
   本机对 300 个随机构型 × 3 种 func 核对 oracle 与解析式（解析式另对 FD 核对过）：角度差 ≤ 4.4e-16，力相对差 ≤ 6.1e-14（`oracle_check.py`）。判据改为 1e-10·max|F|。

## 1. KERNELCRAFT 测试（180，`run_tests_180.sh`，ABI 12 库）

`tests_d3.txt`：**352 passed、2 skipped**（11-22 收尾时 342；新增 10 项）。
基线（11-22 的 78 份计划）：去掉 `explain.cse` 和 `abi_version`（11 → 12）后，除 `derived_sets.json`（新增 `cv_torsion_bias`）外全部相同——原有算子的计划不变。

## 2. PTP1B C2 示范（180，`ptp1b_c2.py` / `run_ptp1b_180.sh` → `ptp1b_20261123T164826/`，exit 0）

- 体系：openmm-ES `experiments/2026-11-22_ptp1b_system/closed`（48,652 原子，8 nm 正交盒），CUDA mixed。
- CV：layer_C2 新增的 20 个（6 个主链二面角 + 2 个 Q266 χ + 12 个 cos / sin），原子用 openmm-ES 自己的 `config_from_dict` + `resolve` 解析；冻结谐振偏置 κ = 1、中心照 layer_C2。
- 共享项报告：二面角请求 20、唯一 8；原子点请求 80、唯一 18。
- 计划：融合 = 3 次发射 / 3 个 kernel（清零、一个二面角 batch、energy_reduce）；不融合 = 22 次。
- 对照：ost_geom_bias = openmm-ES `build/molink` 默认（0.8.15），经 PathAMolink 建；OpenMM 原生 = CustomTorsionForce（周期折回）+ 每个 cos / sin 一个 CustomCVForce。

### 正确性（参照 = OpenMM 原生在 double Context；判据同 M-D 第一段）

| 构型 | 实现 | \|dE\| / 一阶舍入上界 | max\|dF\| / (2 × 噪声) |
|---|---|---|---|
| 初始（max\|F\| 42） | kcf、kcu、ost | 2.25e-6 / 1.45e-4 | 7.21e-5 / 1.41e-4 |
| | omm（mixed） | 2.5e-6 / 1.45e-4 | 7.07e-5 / 1.41e-4 |
| Langevin 200 步后 | kcf、kcu、ost | 1.8e-8 / 1.51e-4 | 5.61e-5 / 1.15e-4 |
| | omm（mixed） | 4.65e-7 / 1.51e-4 | 5.75e-5 / 1.15e-4 |

全部 PASS。**KERNELCRAFT 融合计划与 ost_geom_bias 直接比**：初始 |dE| 8.9e-16、力完全相同；200 步后能量、力都完全相同。
两者都按 openmm-ES 的 contract 实现（PLUMED 符号），OpenMM 原生的 `theta` 与之一致（sin 项也在判据内）。

### 计时（每步附加 µs，与 base 配对，10 轮 × 2000 步，95% bootstrap 区间；base 中位数 555 µs/步）

| 实现 | 每步附加 |
|---|---|
| **KERNELCRAFT 融合（kcf）** | **+30.1 [29.1, 31.5]** |
| ost_geom_bias 0.8.15 | +37.4 [36.4, 38.6] |
| KERNELCRAFT 不融合（kcu） | +133.3 [131.8, 134.8] |
| OpenMM 原生 | +543.4 [542.8, 543.9] |

读法：
- 在这组 20 个"小 CV"上，KERNELCRAFT 融合比 ost_geom_bias 少约 7 µs/步（约 20%），比不融合少 4.4 倍，比 OpenMM 原生少 18 倍。
- 只在 2080 Ti 上测；openmm-ES 在 5090 上量的 C2 增量（+22 µs）是另一台机器、另一个量（层增量），不能直接比。
- 两个模块的固定开销（gather / scatter、转换）都含在内；KERNELCRAFT 的预测（8.95 µs，不含模块常数）比实测低，选择以实测为准。

### decide 三方自选（force_benchmark，三个候选 + 两个备选都在 OpenMM 里实测，3 轮 × 500 步）

实测：kcf 28.6、kcu 132.9、OpenMM 原生 546.0、ost_geom_bias 36.9 µs/步 → 选 `kernelcraft:fused`，与上面的长计时一致；自选耗时 18.8 s。

## 2b. 同一示范在 fulda RTX 5090 上（`ptp1b_20261123T165626/`，16:56–16:57，exit 0）

用户 2026-11-23 说"然后我和 molink 和 openmm-ES 继续 轮流使用 fulda"；openmm-es-62 确认 fulda 空闲、可用；计划表后用户答"跑跑跑"。
同一脚本（`run_ptp1b_180.sh`，Python 用 180 挂到 fulda 的 openmm_dev），标定缓存按身份自动另存一份 5090 的（0.7 s）。

- 正确性：同 180，全部 PASS（初始 |dE| 2.25e-6 / 上界 1.45e-4；200 步后 1.83e-6 / 1.39e-4）；KERNELCRAFT 融合与 ost_geom_bias 能量、力完全相同。
- 计时（base 中位数 208 µs/步，10 轮 × 2000 步）：

| 实现 | 5090 每步附加 | 2080 Ti（§2） |
|---|---|---|
| **KERNELCRAFT 融合** | **+8.2 [8.0, 8.5]** | +30.1 |
| ost_geom_bias 0.8.15 | +19.1 [18.8, 19.3] | +37.4 |
| KERNELCRAFT 不融合 | +102.4 [102.1, 102.6] | +133.3 |
| OpenMM 原生 | +439.0 [438.7, 439.3] | +543.4 |

- decide（OpenMM 里四方实测）：融合 8.6、不融合 102.8、OpenMM 原生 429.3、ost_geom_bias 18.1 µs/步 → 选融合；耗时 5.5 s。
- 读法：5090 上 KERNELCRAFT 融合比 ost_geom_bias 少约 11 µs/步（不到一半），比 2080 Ti 上的差距（7 µs、约 20%）更大。
  openmm-ES 在 5090 上量的"C2 层增量 +22 µs"包含 dwpd / rwpd 以外的 C1 基础，是另一个量，不直接比。

## 2c. ost_geom_bias 0.8.16 候选在 fulda 5090 上（`ptp1b_20261123T175232/`，17:52–17:53，exit 0）

来由：openmm-es-62 做了 ost_geom_bias 0.8.16 候选（`openmm-ES/experiments/2026-11-23_c2_torsion_perf/build_v4`；对方告知：和 0.8.15 逐位相同、tests/molink 208 passed、2080 Ti 上 C2 的 geomBiasKernel 39.4 → 24.4 µs/步，本窗口未核实），请求用本脚本在 5090 上同量重测。
用户 2026-11-23（经 openmm-es-62 转述）："你俩 谁交都行 我要下班 回家再说  181 马上跑别的项目"；对本窗口的计划表直接答"你写   然后disown  你我都不知道结果  我下班"。
改动：`run_ptp1b_180.sh` 的 `run.txt` 记录 `OM_ES_MOLINK_MODULES` 与实际加载的 `.so`（不设时行为不变）。本次 `OM_ES_MOLINK_MODULES=…/build_v4`，`run.txt` 已记。

- 正确性：全部 PASS（初始 |dE| 2.25e-6 / 上界 1.45e-4；200 步后 2.35e-7 / 1.39e-4）；KERNELCRAFT 融合与 ost_geom_bias 0.8.16 能量差 8.9e-16、力完全相同（与 0.8.15 时一样）。
- 计时（base 中位数 207.0 µs/步，10 轮 × 2000 步，95% bootstrap 区间）：

| 实现 | 本次（ost = 0.8.16 候选） | §2b（ost = 0.8.15） |
|---|---|---|
| KERNELCRAFT 融合 | +9.3 [9.2, 9.4] | +8.2 [8.0, 8.5] |
| ost_geom_bias | **+12.1 [11.9, 12.3]** | +19.1 [18.8, 19.3] |
| KERNELCRAFT 不融合 | +103.5 [103.2, 103.7] | +102.4 |
| OpenMM 原生 | +439.7 [438.9, 440.6] | +439.0 |

- decide（OpenMM 里实测）：融合 8.4、不融合 102.8、原生 423.3、ost_geom_bias 11.9 µs/步 → 仍选 KERNELCRAFT 融合；耗时 5.4 s。
- 读法：0.8.16 候选让 ost_geom_bias 在 5090 上每步附加从 +19.1 降到 +12.1 µs（少 7.0 µs，约 37%）；与 KERNELCRAFT 融合的差距从约 11 µs 缩到约 3 µs。
  KERNELCRAFT 融合本次 +9.3，比 §2b 的 +8.2 高 1.1 µs，代码与计划没变，属两次运行之间的差别（没查原因）。
- 结果原定发给 openmm-es-62，但本次跑前该窗口已退出。之后 openmm-ES 新窗口 openmm-es-1f 自己读了本节和 `run.txt`（确认加载 build_v4），告知会照此记进 openmm-ES。

## 3. 没做

- ala2 等小体系。
- 把 KERNELCRAFT 模块和 ost_geom_bias 挂进同一个 MOLINKForce（M-B）跑 C1–C5 全套：C1 的 RMSD、C3 的接触、C4 的 cvpath / pathmsd、C5 水合 KERNELCRAFT 都没有算子，这次只做 C2。
- CSE 的 lowering：批量 kernel 里 φ 仍按算子各算一次（20 次，唯一 8 个）；共享项只报告。
- 自跑计时的预热（11-22 记的问题）没改。

## 未确认（Claude 推断）

- KERNELCRAFT 融合比 ost_geom_bias 快的 7 µs，可能来自 ost_geom_bias 的 geomBias kernel 里 trig 行逐层串行（openmm-ES 11-22 的推断）与 KERNELCRAFT 一个线程算一个 CV 的差别；没有 nsys 拆分。
