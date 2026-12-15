# KERNELCRAFT 可更新表偏置 `cv_torsion_table_bias`（ABI 15，2026-12-15）

用户 2026-12-15："我们现在任务就是大开发 往前快速推"。
任务出处：`docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §2 第 2 条"可更新表偏置"，要求明确插值、周期和越界语义，并复用宿主表更新接口。
全程没跑 git，旧构建目录都没动。

## 结论

- **新算子**：`cv_torsion_table_bias`，U = T(φ1) 或 T(φ1, φ2)。
  - T 是 [−π, π] 上的周期三次样条，与 OpenMM `Continuous{1,2}DFunction` 的样条是同一个。这正是 openmm-ES physics_contract §5 "Table interpolation" 规定的语义。
  - 二面角超出网格时按周期折回。网格只做周期的 [−π, π]，所以没有"越界"情形。
- **系数**：
  - 宿主侧系数（`runtime/table_spline.py`）与 OpenMM 自己的 `SplineFitter` **逐位相同**：1D、2D，周期和非周期都比过，对照是 openmm-ES `libost_spline_host.so`，见 `ost_compare.py`。
  - 系数布局与 openmm-ES ost_geom_bias 的表相同，openmm-ES 算出的表可以直接交给 KERNELCRAFT 模块。
- **运行期改表**：
  - 在 OpenMM 里，模块读 `MOLINKForce` 的同名表（`addTable` / `setTableValues` / `updateParametersInContext`），下一次力评估生效。
  - 没有同名表时，模块用计划里的初值。
- **真 OpenMM 对拍全 PASS**：对照是原生 `CustomCVForce` + `Continuous2DFunction`。体系是 PTP1B，表是 2D 表 T(d181phi, d181psi)，37×37 网格。比了四处：表 A、改成表 B、Langevin 200 步后、动力学中每 50 步换一张表共 500 步后。
- **提交一次表的开销**（kasuga01 2080 Ti，冒烟级，每种 20 次取中位数）：KERNELCRAFT 运行期表 +1.57 ms，原生 `setFunctionParameters` +3.54 ms。基准是 1 步加取能量，5.96 ms。
- **宿主拟合**：37×37 的样条拟合，numpy 向量化后 11 ms。第一版逐格写法要 287 ms，两版结果逐位相同。101×101 要 52 ms。
- **测试**：KERNELCRAFT 整套 383 passed、2 skipped，12-09 是 374，新增 `tests/md/test_torsion_table.py` 9 个。

## 改了什么（都在 `compiler/kernelcraft/` 下）

| 文件 | 改动 |
|---|---|
| `api/operators_registry.py` | 新条目 `cv_torsion_table_bias`。参数：atoms、可选 atoms2、nx、可选 ny、table（运行期表名）、可选 coeff_file（初始系数 .npy，缺省全 0）。条目可带 `optional` 列表。不 batch，不进成本模型 |
| `frontends/validate.py` | 可选参数不报缺。atoms 和 atoms2 各要 4 个互不相同的原子（P108）。atoms2 与 ny 必须同时给或同时不给（P106） |
| `runtime/table_spline.py`（新） | 1D / 2D 系数，移植自 OpenMM 8.5.2 SplineFitter，经 openmm-ES `ost_spline_axis.h`，运算次序照抄；另有求值函数，可接复数，给 oracle 用 |
| `backends/cuda/kernels/cv.cu` | `k_cv_torsion_table`：单线程，φ 与 ∂φ/∂x 的公式同 `k_cv_torsion`，样条求值公式同 ost_geom_bias |
| `kc_api.h`、`kernels/executor.cu`、`kernels/kc_runtime.cu`、`binding_table.py` | op 码 19。ABI 14 → **15**，只新增，不改已有 op |
| `lowering/memory.py`、`lowering/templates.py`、`runtime/executor.py` | 槽角色；lowering 新增系数槽 `table:<名字>`；同名表的系数个数不一致时报错 |
| `runtime/force_region.py` | 新槽角色 `table`；计划文本里写作 `table:<名字>`，旧模块会把它当静态槽。`region["tables"]`、`explain["tables"]` 只在有表时出现。`Prepared.set_table(name, coeffs)` 整表替换；`run(..., tables=)` |
| `operators/oracle/cv.py`、`__init__.py` | oracle：同一样条公式，力用复数步长求导，与 kernel 的解析链式求导不共享公式 |
| `molink_module/kc_molink_module.cu` | 解析 create JSON 的 `"tables"`，绑定 `tables` 缓冲；计划里的 `table:<名字>` 槽有同名运行期表时，每次 bind 改指那张表。元素数与系数个数不等时，create 报错并点名表名。改前备份在 `kc_molink_module.cu.bak_20261215` |
| `tests/md/test_torsion_table.py`（新） | 9 个测试，见下 |
| `tests/frontend/test_register_operator.py` | 派生集合的基线加上 `cv_torsion_table_bias`。11-23 加 `cv_torsion_bias` 时也是这样改的 |

构建脚本是 `build.sh`，配置同 abi14：
- `build/kernelcraft-abi15/sm_{75,120}`；
- `build/kc_module-abi15`，用 conda 编译器编，fulda 也能用。

## 验证

1. **样条与 OpenMM**：
   - `spline_check.py`，Reference 平台 double，每种 200 个随机点，周期轴的点有超出网格的。值差 ≤ 2.2e-14，导数差 ≤ 2.1e-13。
   - `ost_compare.py`：与 OpenMM SplineFitter 比，6 种形状都逐位相同。
2. **KERNELCRAFT 测试**（kasuga01，`tests_abi15.txt`）：
   - 前端校验，以及不进融合组。
   - 抽查样条与 OpenMM 的一致性。
   - GPU 上 1D / 2D 与 oracle 比。判据同 test_torsion：能量相对 1e-12，力 ≤ 1e-10·max|F|。整表替换后同样比一次，结果确实变了。
   - φ = ±π 两侧（格子跨周期边界）加上原子平移整数个盒长。
   - 融合计划里 torsion batch 与表偏置并存。
   - 计划文本里的 `table:bias` 行。
3. **真 OpenMM**（`module_check.py`，kasuga01 2080 Ti，有 primary-context shim，`k01_20261215T152603/`）：
   - 判据沿用 M-D 第一段：|dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F‖，力 ≤ 2 × 原生 mixed 与 double 之差。

| 检查点 | KERNELCRAFT 运行期表（dE/上界，dF/噪声） | 原生 mixed（dE/上界） | 计划初值组（与 oracle 比） |
|---|---|---|---|
| 表 A | 0.0056，0.42 | 0.0070 | 0.0056，0.42 |
| 改成表 B | 0.0013，0.50 | 0.0028 | 仍是表 A：1.3e-4，0.04 |
| 200 步后 | 0.018，0.49 | 0.019 | 0.0018，0.13 |
| 动力学中换 10 张表、500 步后 | 0.0059，0.46 | 0.0062 | 7.2e-4，0.09 |

## 接作业：本地 MetaD（2026-12-15，kasuga01 冒烟）

**runtime**：`SegmentRunner` 新增可选参数 `local_tables`（`molink/runtime/segment.py`，接口 `LocalTables` 在 `interfaces.py`）。
- 每个边界读完 CV、执行完日程之后，调 `local_tables.tables(step, cv)`，得到要提交的表，用 `CommitTarget.set_table` 提交，版本 +1。新表管 (b, b + n]。
- checkpoint 时，当前表和方法状态写进 state.json 的 `"local"` 块，其中的数组进 `tables_<step>.npz`（同 SidecarRunner 的约定）。续跑时先校验，再 `set_table` 并恢复方法状态。
- 不传 `local_tables` 时，state.json 和文件都与原来一样。改前备份在 `segment.py.bak_20261215`、`interfaces.py.bak_20261215`。
- 方法代码（山丘规则）属于使用者，不进 runtime，与 RUNTIME_DESIGN §7.3 的分工一致。

**回归**：`tests/runtime/test_local_tables.py`，2 个测试，Reference 平台。
- 一口气跑 600 步，与先跑 300 步存 checkpoint、新 Context 再续跑到 600 步比：colvar 逐字相同，bias_versions 逐字相同，最终表逐位相同。
- 不传 `local_tables` 时没有 `"local"` 块，也不产生 `tables_*` 文件。
- MOLINK 原有的 `tests tests/observer tests/runtime` 265 个仍全过（不含新文件）。

**GPU 作业**：`metad_job.py`、`run_metad_k01.sh`，结果在 `metad_k01_20261215T153456/`。
- 体系 PTP1B，2D 表 T(d181phi, d181psi)，37×37 网格。每 500 步在当前 (φ, ψ) 加一个周期高斯山丘（高 1.2，宽 0.35 rad，无回火，演示用的本地方法），每 10 段一个 checkpoint，`DeterministicForces = true`。
- **续跑**：kct 一口气 4000 步，与"2000 步存 checkpoint、新进程续跑到 4000 步"比，colvar、bias_versions、最终表都**逐位相同**。
- **原生臂**：omm 两次运行在第一个边界（500 步，尚未续跑）就已经不同。原生 CustomCVForce 臂在这个配置下本身就不能逐位复现，所以它的续跑无法逐位核对。原因没查。
- **每次提交的耗时**（中位数，8 次）：kct 宿主拟合 6.0 ms + 上传 0.48 ms；omm 的 `setFunctionParameters` + `updateParametersInContext` 共 1.32 ms，OpenMM 在 C++ 里拟合。按每 500 步提交一次折算，kct 约 13 µs/步，omm 约 2.6 µs/步。宿主 numpy 拟合是 kct 提交的大头。
- 4000 步的稳态每步时间（2080 Ti，冒烟级，不作数）：base 626、kct 682、omm 674 µs/步。正式计时要在 fulda 上做。

## 整作业计时：fulda RTX 5090（`metad_fulda_20261215T155527/`，用户 2026-12-15 看过计划后说"开干"）

- **设置**：同上面的本地 MetaD 作业，每次 100,000 步（200 ps），共提交 200 张表、写 20 个 checkpoint。3 轮 × 三臂，每轮顺序用固定种子打乱，每次都是全新进程。checkpoint 写 fulda 本地盘。
- **环境**：启动前 load 0.00，GPU 空闲；时间 15:55:27 ～ 15:59:09；三臂都 rc 0。
- **汇总**：`python summarize_metad.py metad_fulda_20261215T155527`。

| 臂 | 作业墙钟 run | 比 base 多（同轮配对） | 稳态每步 | 每步附加 | 每次提交 |
|---|---|---|---|---|---|
| base（无偏置） | 21.57 s | — | 215.2 µs | — | — |
| **KERNELCRAFT 表** | 23.47 s | **+1.89 s（+8.8%）** | 234.1 µs | **+18.9** | 拟合 1.11 ms + 上传 0.055 ms |
| OpenMM 原生 Continuous2DFunction | 24.21 s | +2.63 s（+12.2%） | 241.6 µs | +26.4 | 0.21 ms |

- 表中是 3 轮的中位数。3 轮范围：KERNELCRAFT +1.88 ～ +1.95 s，原生 +2.63 ～ +2.86 s。每步附加的范围：KERNELCRAFT 18.8–18.9，原生 26.3–26.4 µs。
- **结论**：KERNELCRAFT 表偏置的作业附加开销比原生少约 28%（每步 18.9 对 26.4 µs）。
- **提交**：在 fulda 的 CPU 上，宿主拟合降到 1.1 ms，按每 500 步一次折算约 2.2 µs/步，只占 KERNELCRAFT 每步附加的一小部分。
- **18.9 µs 里有什么**：既有表偏置 kernel 本身（单线程），也有模块每步的固定开销，即 48,652 个原子的坐标 float→double、力 double→float，加上 energy_reduce。两部分没有拆开量。TODO[2c] 那个作业（20 个 CV，融合）的附加是 11.4 µs/步，可作参照。

## 通用表偏置 `cv_table_bias`：距离轴、非周期截断（2026-12-15 晚，用户选"2"）

- **新算子**：同在 ABI 15，op 20。每个轴的 CV 可以是二面角（4 个原子）或距离（2 个原子，最小镜像）。
  - 周期表（`periodic = 1`）：周期样条，自变量按 hi − lo 折回，只允许二面角轴。
  - 非周期表（`periodic = 0`）：自然样条，自变量截断到 [clamp_lo, clamp_hi]，超出时偏置取边界值、力为 0。
  - 截断区间缺省为网格往里收 8 ulp，与 openmm-ES `_clamp_limits` 相同（physics_contract §5 N1，用户决定）；给了 `clamp_*` 就再取交集。
  - 系数和运行期替换与 `cv_torsion_table_bias` 相同（`table:<名字>` 槽 / MOLINKForce 同名表）。
- **代码**：
  - 注册表与校验：周期表的轴只能是二面角；每轴原子个数（P108）；2D 参数要给就给全；lo < hi。
  - `lowering/templates.py`：`table_axes`、`pack_table`。
  - `cv.cu`：`k_cv_table`。
  - 执行器、绑定表、槽角色、oracle 都有对应改动。
  - `cv_torsion_table_bias` 不动。
- **测试**：`tests/md/test_table_bias.py` 7 个。
  - 前端校验；缺省截断区间等于 openmm-ES 的 8 ulp。
  - 1D 距离在网格内；距离超出网格上沿时，能量等于截断点的值、表力全为 0。
  - 2D（距离 × 二面角非周期；二面角 × 二面角周期）与 oracle 比。
  - 周期情形与 `cv_torsion_table_bias` 用同一张表时结果一致。
  - KERNELCRAFT 整套 **390 passed**、2 skipped（`tests_abi15.txt`）。
- **真 OpenMM**（`module_check_np.py`、`run_np_k01.sh`，kasuga01，`np_k01_*` 中最新的一次）：
  - 对照：原生 `CustomCVForce("tab(min(max(d, clo), chi), min(max(psi, clo2), chi2))")` + 非周期 `Continuous2DFunction`，也就是 openmm-ES PathBMetaD 的写法。
  - 两轴：距离 (2963, 2986)，d181psi。37×37 网格。
  - 两种情形：
    - inside：网格 [d0 − 0.25, d0 + 0.05]，距离在网格内；
    - outside：网格 [d0 − 0.4, d0 − 0.1]，整个过程距离都在网格外（0.416–0.432 nm，上沿 0.329 nm），截断一直生效。
  - 检查点同上（表 A、表 B、200 步后、换 10 张表 500 步后），KERNELCRAFT 运行期表与原生 **全部 PASS**。
  - 提交开销：KERNELCRAFT +0.19–0.21 ms，原生 +0.55–0.63 ms。
- **判据更正**：计划初值组（kcp）第一次跑时，力的判据借用了原生"当前那张表"下 mixed 与 double 之差作噪声，这不是 kcp 所用表 A 的噪声；oracle 用的又是 `getState` 的坐标，而模块拿到的是 float 坐标。因此 4 处力判据失败（inside 第一次 2 处、outside 2 处），能量都在上界内。
  - 现在 kcp 只用能量判，力差照样记录。这组只用来确认它一直停在表 A，换表后能量差别很大，足以分辨。
  - 周期版 `module_check.py` 当时用的是同一个判据，碰巧都过了，结果没有重跑。

## 角度轴与 3D 表（2026-12-15 晚；用户："我们今天和明天主要工作是增加功能"）

- `cv_table_bias` 扩到 **1–3 轴**，新增**角度轴**（kind `angle`，3 个原子，顶点为中间原子，θ = atan2(|u×v|, u·v) ∈ [0, π]，与 OpenMM CustomAngleForce 的 theta 同义）。
  - 周期表仍只允许二面角轴。
  - 发射数据布局改为 3 轴：ints 20 个、dbls 12 个，见 `kc_api.h`。还在 ABI 15 里，因为 ABI 15 尚未提交。
- **3D 样条系数**：`table_spline._coefficients3` 移植自 OpenMM 8.5.0 `SplineFitter::create3DSpline`。
  - 源码从 GitHub `openmm/openmm` tag 8.5.0 下载，副本在 `upstream_openmm/SplineFitter.cpp`，只读。
  - 64×64 稀疏权重表从源码逐字抽出，`upstream_openmm/wt3d.txt` 有 2064 个数，已嵌进代码。
- **验证**：
  - `ost_compare.py`：与 OpenMM create3DSpline（openmm-ES `ost_spline3d`）在 [7,6,5]、[12,9,10] 两种形状、周期和非周期下都**逐位相同**。
  - 测试新增 5 个：前端校验；3D 样条对 OpenMM Reference `Continuous3DFunction` 的抽查；1D 角度；3D 周期（三个二面角）；3D 非周期（距离 × 角度 × 二面角）。kernel 与 oracle 都在判据内。
  - KERNELCRAFT 整套 **395 passed**、2 skipped。
- **没做**：角度轴和 3D 表在真 OpenMM 里对原生力的对拍没做；模块路径与 2D 相同，只是 kernel 不同。

## RMSD 偏置 `cv_rmsd_bias`（2026-12-15 晚，功能 B 第一部分）

- **新算子**：ABI 15，op 21。CV 是 openmm-ES physics_contract §1.2 的 rmsd 的一个子集：
  - type optimal，对齐与位移用同一组等权原子，两组都去几何中心；
  - Horn 四元数求最优真转动；s = RMSD（nm），`squared = 1` 时为均方（nm²）；
  - PBC 时组内按给定次序链式补全（PLUMED makeWhole）。
- **偏置**：U = ½k(s − at)²；**k、at 可绑定全局参数**，可做拉伸或伞形窗口。
- **kernel**：单 block，依次做补全、归约、转动、施力。最优转动下 dMSD/dx_i = (2/m)(x̃_i − Rᵀỹ_i)，中心与转动的导数项在最优处为 0。
- **oracle**：SVD（Kabsch），与 kernel 算法不同、不共享代码；力用同一解析式，另用中心有限差分核对。
- **测试**：`tests/md/test_rmsd_bias.py` 7 个。
  - 前端校验；
  - oracle 力对中心有限差分（判据 1e-7·max|F|，按舍入误差估计）；
  - GPU 与 oracle 比，RMSD 和 squared 两种；
  - 组内部分原子平移整数个盒长后结果不变；
  - 全局参数绑定 k / at 写进计划。
  - KERNELCRAFT 整套 **402 passed**、2 skipped。
- **真 OpenMM**（`module_check_rmsd.py`、`run_rmsd_k01.sh`，kasuga01，`rmsd_k01_20261215T232220/`）：
  - 对照：原生 `RMSDForce`（等权、最优叠合）+ `CustomCVForce` 谐振，全局参数同名。
  - 体系：PTP1B，组 = 原子 2900–3099 中的 108 个重原子；参考结构 = 初态组坐标加 0.05 nm 噪声后整体转动、平移。
  - 初态、改 at（0.02 → 0.08）后、300 步后三处**全 PASS**。KERNELCRAFT 的 dE/上界 ≤ 0.0015，原生 mixed ≤ 0.053，KERNELCRAFT 离 double 参照更近。
- **边界**：不支持对齐 / 位移权重不同（PLUMED 的 align ≠ displace）和 type simple；组是一个 block 串行补全，组很大时没量过性能。

## RMSD 轴与配位数轴（2026-12-16，功能 B 第二部分与 C；用户："继续做就行了"）

- **新增轴类型**：`cv_table_bias` 的轴现在共 5 种：二面角、距离、角度、**RMSD**、**配位数**。
  - RMSD 轴：原子组 + `ref_file<后缀>`，可选 `squared`。CV 与 `cv_rmsd_bias` 相同（OPTIMAL 等权，PBC 链式补全）。
  - 配位数轴：组 A = `atoms<后缀>`，组 B = `atoms_b<后缀>`，C = Σ_{a≠b} 1/(1 + (r/r0)^p)，与 `cv_contact_bias` 的 CV 相同；参数 `r0<后缀>`、`p<后缀>`（偶数）。
  - 这两种轴都不能用于周期表。
- **kernel**：
  - 通用表 kernel 改为单 block（256 线程），搬到新编译单元 `kernels/table_bias.cu`。
  - 二面角、距离、角度仍由线程 0 算；RMSD、配位数的归约与施力由整个 block 分担。
  - RMSD 用的 Jacobi 在 `table_bias.cu` 里复制了一份同算法的 `kc_tb_jacobi4`，`rmsd.cu` 原有的 `kc_jacobi4` 不动，避免改到 `rmsd_observer`。
  - 二面角几何函数 `kc_torsion_geom` 从 `cv.cu` 挪进 `kernels/geom.cuh`。
  - 两个 CMakeLists 都加了 `table_bias.cu`。
- **打包布局**：整数和浮点打包改为"每轴 4 个槽 + 尾部"：组原子放在整数尾部，RMSD 参考坐标放在浮点尾部；新增一个 scratch 槽放补全后的坐标。仍在 ABI 15 里。
- **oracle**：改为链式法则 F = −Σ dT/dt · dt/ds · ∂s/∂x。其中 ∂s/∂x 对 RMSD 用最优转动解析式，其余轴用复数步长；dT/dt 用对样条的复数步长。
- **测试**：`test_table_bias.py` 新增 5 个，共 17 个。
  - 前端校验（rmsd 缺 ref_file、配位数缺 r0、rmsd 用于周期表都会报错）；
  - 1D RMSD 轴（RMSD 和 squared 两种）；1D 配位数轴；
  - 3D（RMSD × 二面角 × 配位数）与 oracle 比，以及组原子平移整数个盒长后结果不变。
  - KERNELCRAFT 整套 **407 passed**、2 skipped。
- **真 OpenMM**（`module_check_grp.py`、`run_grp_k01.sh`，kasuga01，`grp_k01_20261216T014442/`）：
  - 两组都是 2D 非周期表，37×37，第 2 轴是 d181psi，原生用 `min(max())` 截断。
    - RMSD × d181psi：原生 `RMSDForce`，组为原子 2900–3099 的 108 个重原子。
    - 配位数 × d181psi：原生 `CustomBondForce` 对所有不同原子对求开关函数之和，组 A 为 2960–2979 的重原子，组 B 为 2980–3019 的重原子，r0 = 0.45 nm，p = 6，s0 = 63.25。
  - 四处（表 A、表 B、200 步后、换 10 张表 500 步后）**全 PASS**。
  - 开跑时 kasuga01 的 GPU 被别的进程占着（46%），这次的提交开销数字不作数。

## 路径 CV 轴 path_s / path_z（2026-12-16）

- **新增轴类型**：`cv_table_bias` 再加 `path_s`、`path_z`，即 PLUMED PATHMSD，语义见 openmm-ES `docs/rmsd_path.md` 与合同 §1.2。
  - d_k = 到第 k 帧的 OPTIMAL 等权 MSD（nm²）。
  - s = Σ k·e^(−λ(d_k − d_min)) / Σ e^(−λ(d_k − d_min))，帧号从 1 起。
  - z = −ln Σ e^(−λ(d_k − d_min)) / λ + d_min（nm²）。
  - 参数：原子组 `atoms<后缀>`、帧 `frames_file<后缀>`（[N, m, 3]，N ≥ 2）、`lambda<后缀>`（nm⁻²）。不能用于周期表。
- **kernel**（`table_bias.cu`）：
  - 组坐标补全并去中心之后，逐帧由 block 协作求协方差、四元数转动、MSD；每帧的转动和 d_k 存在 scratch（每帧 10 个 double）。
  - 线程 0 以 d_min 平移做 log-sum-exp，得到 s 或 z 以及系数 ∂s/∂d_k。
  - 施力：∂s/∂x_i = Σ_k c_k (2/m)(x̃_i − R_kᵀ ỹ_ki)，block 并行。
  - 各帧参考坐标在宿主上就去好几何中心。
  - 把转动求解和"补全 + 求中心"抽成两个设备函数（`kc_tb_rotation`、`kc_tb_whole_center`）；RMSD 轴原来的代码没改。
- **oracle**：每帧用 `cv_rmsd_value`（SVD）算 MSD 和解析梯度，再按同一公式组合。
- **测试**：`test_table_bias.py` 新增 6 个，共 23 个。
  - 前端校验；
  - oracle 的 ∂s/∂x 对 s 的中心有限差分，s 和 z 两种（判据 1e-7·max|G|，按舍入误差估计）；
  - 1D path_s、1D path_z 与 oracle 比；
  - 2D（path_s × path_z，8 帧）与 oracle 比，以及组原子平移整数个盒长后结果不变。
  - KERNELCRAFT 整套 **413 passed**、2 skipped。
- **真 OpenMM**（`module_check_grp.py --case path`、`run_path_k01.sh`，kasuga01，`path_k01_20261216T015750/`）：
  - 对照：`CustomCVForce` 里放 8 个 `RMSDForce`，表达式 d = Σ k·e^(−λr_k²) / Σ e^(−λr_k²)（不做 d_min 平移），与 d181psi 组成 37×37 非周期表，用 `min(max())` 截断。
  - 8 帧由初态组坐标逐帧平移、加噪声、整体转动得到，λ = 2.3 / median(d_k)，s0 = 4.01。
  - 四处**全 PASS**。

## 通用解析偏置 `cv_bias`（2026-12-16，功能 D）

- **新算子**：ABI 15，op 22。在单个 CV 上加 openmm-ES physics_contract §2 的三种偏置：
  - harmonic：½κd²；
  - upper_wall：κ((d + offset)/eps)^exp，d + offset > 0 时起作用；
  - lower_wall：κ(−(d − offset)/eps)^exp，d − offset < 0 时起作用；
  - d = s − at，二面角折回到 (−π, π]。
- **适用的 CV**：二面角、距离、角度、RMSD、配位数、路径 s、路径 z 共 7 种，原子和组参数与 `cv_table_bias` 的轴同名。
- **参数**：κ、at 可绑定全局参数；exp（缺省 2）、eps（缺省 1）、offset（缺省 0）是常数，与 openmm-ES 相同。
- **kernel**：与 `cv_table_bias` 共用 `table_bias.cu` 里的 `k_cv_table`，多了 `func` 等参数。func = 0 走样条表，非 0 时线程 0 改用解析函数。宿主入口是 `kc_cv_bias`；κ、at、eps、offset 放在发射记录的 dbls 里，所以能直接绑定全局参数。
- **测试**：`tests/md/test_cv_bias.py` 22 个。
  - 前端校验；
  - 6 种 CV × 3 种函数共 18 个组合，与 oracle 比（墙都在起作用）；
  - 墙不起作用时能量与力恰为 0；
  - 二面角 at = ±3.1 时差值折回，结果与 `cv_torsion_bias` 一致；
  - κ / at 绑定写进计划。
  - KERNELCRAFT 整套 **435 passed**、2 skipped。
- **真 OpenMM**（`module_check_bias.py`、`run_bias_k01.sh`，kasuga01，`bias_k01_20261216T020221/`）：
  - 一个计划里三项，原生用同义的自定义力，全局参数同名：
    - 角度 upper_wall（原生 CustomAngleForce + step）；
    - 配位数 lower_wall（原生 CustomCVForce 套 CustomBondForce 求和）；
    - d181psi harmonic，at = 3.1（原生 CustomTorsionForce 周期折回）。
  - 初态、改 at（角度 at、二面角 at = −3.1）后、300 步后**全 PASS**。300 步后配位数越过 at，下墙不再起作用。

## 组心距离 CV（com_distance，2026-12-16）

用户 2026-12-16："继续做就行了"。

- **定义**：kind `"com_distance"` 是组 A = `atoms<sfx>`、组 B = `atoms_b<sfx>` 两组加权中心之间的距离。
  - 权重缺省相等；`weights_file<sfx>` 可给 [na + nb] 个正数（先 A 后 B，例如质量）。
  - PBC 下各组先按组内次序链式补全（同 RMSD 轴），两中心之差再取最小镜像。
  - 可以用作 `cv_table_bias` 的轴，也可以作为 `cv_bias` 的 CV，所以 CV 共 8 种。
- **kernel**：在 `table_bias.cu` 新增 `kc_tb_whole_wcenter`（块协作补全 + 加权中心）和 kind 7 的值与力。
  ∂s/∂x_i 在组 A 是 −(w_i/W_A)ê，在组 B 是 +(w_j/W_B)ê；一个原子同时在两组时，两份贡献相加。
- **测试**：KERNELCRAFT **443 passed**、2 skipped（`tests_abi15_com.txt`）。新增 8 个：
  - 前端（缺 atoms_b、周期表报错）；
  - oracle 梯度对中心差分（加权、PBC）；
  - 1D 等权 / 加权与 oracle 比，并做 PBC 平移不变性检查；
  - 2D 组心距离 × 角度（两组有重叠原子）；
  - cv_bias 的 com_distance × 3 种函数。
- **真 OpenMM**（`module_check_com.py`、`run_com_k01.sh`，kasuga01，GPU 空闲，`com_k01_20261216T022221/`）：
  - 体系 PTP1B；组 A 是 2960–2979 的 11 个重原子，组 B 是 3100–3139 的 20 个重原子。
  - 一个计划里两项：
    - `cv_bias`：质量加权，harmonic，at 是全局参数；原生用 CustomCentroidBondForce，组权重缺省就是质量。
    - `cv_table_bias`：等权，1D 自然样条 40 节点；原生用 CustomCentroidBondForce（权重全 1）+ Continuous1DFunction，再加截断。
  - 初态、改 at、Langevin 300 步后**全 PASS**（dE/bound ≤ 0.0032，dF/noise ≤ 0.25）。

## 回转半径 CV（gyration，2026-12-16）

- **定义**：kind `"gyration"`，R_g = sqrt(Σ w_i |X_i − c|² / Σ w_i)。
  - 组 = `atoms<sfx>`；权重缺省相等，`weights_file<sfx>` 给 [m] 个正数。
  - PBC 下组内链式补全。
  - 可作 `cv_table_bias` 的轴，也可作 `cv_bias` 的 CV，所以 CV 共 9 种。
- **kernel**：kind 8，复用 `kc_tb_whole_wcenter`；∂s/∂x_i = w_i (X_i − c)/(W s)。
- **入口写法**：在 molink.forces 入口 `kernelcraft_region` 里，`weights_file<sfx>` 写 `"@mass"` 时，从 System 取该轴组的质量
  （com_distance 先 A 后 B），写成 `<base_dir>/<算子名>.<键>.mass.npy`。测试 `tests/test_forces_kernelcraft.py::test_mass_weights`。
- **测试**：KERNELCRAFT **449 passed**、2 skipped（`tests_abi15_gyr.txt`）。新增 6 个：
  - oracle 梯度对中心差分，并按定义直接核对；
  - 1D 等权 / 加权，加 PBC 平移不变性检查；
  - cv_bias 的 gyration × 3 种函数。
- **真 OpenMM**（`module_check_gyr.py`、`run_gyr_k01.sh`，kasuga01，GPU 空闲，经入口 `kr.build`）：
  - 组是 PTP1B 2900–3099 的 108 个重原子。两项：
    - `cv_bias`：质量加权（`@mass`），harmonic；
    - `cv_table_bias`：等权 1D 表。
  - 原生实现是 CustomCVForce 套 CustomExternalForce 求和，按 R_g² = Σm|r|²/M − |Σm r|²/M² 计算。
  - 最终运行 `gyr_k01_20261216T022833/`：初态、改 at、300 步后**全 PASS**，dF/noise 0.02–0.06。
  - **前几次运行的问题出在参照上**（`gyr_k01_20261216T022639/`、`…022716/`、`…022745/`）：
    - 原生起初用逐粒子参数 `m` 存质量。double Context 对 float64 oracle 一直差约 4.5e-7（相对 1e-6），
      而 kc 的 dF 随之稳定在 ~4.5e-7。原生 mixed 的噪声这几次是 3.7e-7–1.2e-6，所以 300 步那个检查点有两次 FAIL，
      dF/noise 分别为 1.25 和 1.99。
    - 改成按质量取值分组、写成表达式里的双精度常数后，double Context 对 oracle 降到 ≤ 8.3e-10，判据没动。
    - 推断：CUDA 上自定义力的逐粒子参数是按 float 存的，double 模式也一样；R_g² 的相消再把质量的 float 舍入放大约 86 倍。
      这一条是由上面数字的变化推出的，没有去查 OpenMM 源码。
  - 诊断（不作判据）：
    - kc 对 float64 oracle（用 float32 舍入后的位置，也就是力 kernel 读的 posq）：|dE| ≤ 1.7e-15，max|dF| ≤ 1.8e-8；
    - 用 getState 的位置（mixed 下含修正项）时：max|dF| ≤ 1.4e-7。
    - 所以 kc 与 double 参照之差主要来自 mixed 的 float32 位置输入。

## 没做 / 边界

- 表轴的 CV 有二面角、距离、角度、RMSD、配位数、路径 s / z、组心距离、回转半径九种（`cv_table_bias`）；配位数轴对 A × B 全部原子对求和，没用邻居表；一张表的各轴周期性必须相同（与 OpenMM 一样）；角度在 0 和 π 处梯度奇异（sinθ → 0），没做特殊处理。
- 表偏置算子不 batch，每个算子一次发射。一个作业通常只有一两张表，没做成本模型。
- openmm-ES 的 PathBMolink 换用 KERNELCRAFT 模块的事，属于 openmm-ES 那边。
- 本地 MetaD 只是演示用的山丘规则（无回火、无 PLUMED 的 lag-1 时序）。
- kct 的提交由宿主 numpy 拟合主导（37×37 约 6 ms）。改成 C++ 或在设备上拟合（openmm-ES 0.8.21 有设备拟合）还没做。
- 整作业计时只有这一种作业（一张 37×37 二维表、48,652 原子），只在 5090 上做了。
- 提交开销是 kasuga01 上的冒烟数字，GPU 是否同时被别的窗口占用没查。
