# MOLINK 文档索引（2026-12-23 整理）

> **接手顺序：[当前状态](STATE.md) → 本索引 → 要接的那一份。** 做过什么、还剩什么见 [施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)。没有单独的交接文档。
> 分工（12-16）：增强采样归 openmm-ES，MOLINK 负责通用底座。
> **运行 cuEquivariance 模型必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**（写在运行脚本里；用户 2026-12-04："写脚本但是务必文档提示之后所有人"；证据与适用范围见 [`experiments/2026-12-04_cueq_cache/RESULTS.md`](../experiments/2026-12-04_cueq_cache/RESULTS.md)）。
> **`docs/archive/` 已封存：不读、不扫、不当现状**（用户 2026-11-16："你直接锁上 再也不读  好多历史玩意儿"；2026-12-07："就是 你挪到 存档文件夹里  然后 你 工作的时候别扫。。。"）。递归搜索文档时排除它。2026-12-07 存入：论文草稿 v2–v4、11-18～11-27 的 6 份交接、`CODE_GAPS_2026-11-20.md`、本索引移出的历史段落 `INDEX_LOG_2026-11.md`；2026-12-23 存入：11-30 与 12-04 的交接、`PLAN_2026-11-23_JAX_OPERATORS.md`。

## 0. 项目结构（三层，用户 2026-11-16）

| 部分 | 管什么 | 代码 |
|---|---|---|
| MOLINK（核心底座） | 模块接入、调度、进程与资源、契约、通用作业 runtime | `molink/`（manifest、`observer/`、`forces/`、`runtime/`、`jaxmlp/`；runtime 出处见 `molink/runtime/EXTRACTION.md`）；`projects/openmm-kokkos/src/`（`MOLINKForce`、`abi.module`、NeighborPairs）；`adapters/`、`sdk/` |
| HamiltonianIR | 物理语义、组合是否合理、插件准入 | `physics/hamiltonianir/` |
| KERNELCRAFT | step 内在 GPU 上怎么合 | `compiler/kernelcraft/`（当前 ABI 16，构建见 §4） |

## 1. 描述现有代码的设计稿与契约

| 文件 | 内容 | 代码 |
|---|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`、`MOLINK_CONSTRUCTION_PLAN_v0.1.md` | ARCH 总设计稿与施工计划（10-25） | 部分实现（见下各行） |
| `docs/CONTRACT_v0.2.md` | 模块契约 v0.2（用户 10-29"加"） | `molink/manifest.py`：v0.1 force_provider + v0.2 三 kind |
| `docs/MERGE_KOKKOS_PLAN.md` | 与 openmm_kokkos 融合，`MOLINKForce` | `projects/openmm-kokkos/src/MOLINKForce.{h,cpp}` |
| `docs/ABI_MODULE_LOADER_DESIGN.md` | 通用 C ABI 装载器 `abi.module` | `projects/openmm-kokkos/src/` |
| `docs/NEIGHBOR_LIST_DESIGN.md` | 借 OpenMM 邻居表给 C ABI 模块 | `projects/openmm-kokkos/src/backends/NeighborPairsCuda.h` |
| `docs/MULTI_MODULE_FORCE_DESIGN.md` | M-B（含 M-C）：一个 MOLINKForce 挂多个 abi 模块 | 已实施；真实双模块对拍 `experiments/2026-11-22_mb_real_multimodule/` |
| `docs/MODULE_DATAFLOW_DESIGN.md` | P3.1 / P3.2：模块间共享 GPU buffer、模块依赖图（拓扑序）、`module_graph` 入口（2026-12-16）；§11 同源与梯度契约、§12 不同 cutoff 共享（2026-12-22）、§13 几个区域共用边表（2026-12-23，2080 Ti 验收通过） | 已实施；验收 `experiments/2026-12-16_module_dataflow/RESULTS.md`、`experiments/2026-12-22_edge_provenance/RESULTS.md` |
| `docs/MOLINK_ASYNC_EXECUTION_DESIGN.md` | MOLINKForce 异步执行（`setAsyncExecution`，默认关） | 已实施；5090 DHFR 每步省 31.4 µs `experiments/2026-11-24_molink_async/` |
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | JAXPBSA observer + sidecar | `molink/observer/` |
| `docs/RUNTIME_DESIGN.md` | 通用作业 runtime（段循环、联合 checkpoint） | R1/R2/R4 已做；R3 推迟；R5 在 openmm-ES 侧。**改 `molink/runtime/` 的行为前先通知 openmm-ES**（他们的 SegmentRunner / SidecarRunner 是我们的子类） |
| `docs/JAX_MLP_DESIGN.md` | JAX MLP `force_provider` | 已做到 DPA4 与 `JaxForce`，详见 JAX 底座计划行（§2） |
| `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` + `docs/KERNELCRAFT_DESIGN_SUITE.md`（V0 套件索引）+ `docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md` | KERNELCRAFT RFC 与 V0 套件 | `compiler/kernelcraft/`；V0、V1 证据 `experiments/2026-11-1{3,4,5}_kernelcraft_*/` |
| `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` | KERNELCRAFT 力区域经 abi.module 接进 MOLINKForce（M-D） | 第一段：`experiments/2026-11-20_md_force_region/`（DHFR，32 CV 融合 +18.5 µs / 不融合 +254 / 原生 +391）；第二段代码基础 D1–D6 `experiments/2026-11-22_md2_foundation/`；二面角 + cos/sin（ABI 12）PTP1B C2 `experiments/2026-11-23_md2_torsion/`。CSE lowering 已做（12-08 二面角、12-16 通用 CV 组）`experiments/2026-12-16_kc_p2/` |
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md`、`semantics.md` | HamiltonianIR 设计与可执行契约 | `physics/hamiltonianir/src/` |
| `physics/hamiltonianir/docs/adr/ADR-006…008` | 观测插件 `observable_record`、插件登记与退出、**力模块准入（ADR-008，2026-12-07 接受）** | `plugins/`；`molink/observer/admission.py`；H2 首例 `experiments/2026-12-07_h2_force_admission/` |

## 2. 施工计划、草稿与实验

| 文件 | 内容 | 状态 |
|---|---|---|
| [C ABI v1 收敛与物理量扩展设计](DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md) | 统一状态检查 `check_status`、能力自报、高精度力通道（`forces_f64`/`forces_fixed64`）、`virial` 与 `atom_energies`（2026-12-18） | ✅ 已实施（2026-12-22）`experiments/2026-12-22_abi_v1/RESULTS.md`；真实模型的维里与每原子能量 `experiments/2026-12-22_virial/RESULTS.md` |
| 同上，后加的可选符号 | minor 2：`parameter_derivatives`；minor 3：模块内部状态。约定以 `sdk/include/molink/abi.h` 为准 | 见本表[参数导数](DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)、[模块身份与内部状态](DESIGN_2026-12-23_MODULE_LIFECYCLE.md)两行 |
| [声明式组合与自动调度设计](DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md) | `molink.compose` 四阶段编排、HamiltonianIR 静态契约核对、自动共享/并发决策、P4.5 不同 cutoff 共享、MACE SDK 与 `SidecarRunner` 调度（2026-12-18） | ✅ 已实施（2026-12-22）`experiments/2026-12-22_compose/RESULTS.md` |
| [System 补丁、多副本恢复与诊断治理设计](DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md) | `SystemPatch` 声明式改写（ML/MM、cuPotential 替换）、多副本两阶段原子恢复、显存预算、`molink doctor` 与轻量 CUDA event 探针（2026-12-18） | ✅ 已实施（2026-12-22）`experiments/2026-12-22_substrate/RESULTS.md` |
| [Hamiltonian 组合与归约层设计](DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md) | 模块权重（可绑 Context 参数）、只观测的模块、GPU 上的力分歧、多 Hamiltonian 能量矩阵（2026-12-22） | ✅ 已实施（2026-12-22）`experiments/2026-12-22_reduction/RESULTS.md` |
| [多模型集成](DESIGN_2026-12-22_COMMITTEE.md)、[局部原子映射与 ML/MM](DESIGN_2026-12-22_REGION_MODEL.md) | 组合配置的 `committee`；`export --region` 与 `system_patches` 组成 ML/MM（2026-12-22） | ✅ 已实施（2026-12-22）`experiments/2026-12-22_{committee,region}/RESULTS.md`；蛋白残基（2026-12-24）[结果](../experiments/2026-12-24_residue/RESULTS.md) |
| [多 Hamiltonian 求值](DESIGN_2026-12-23_STATES.md) | `molink.forces.states` 与组合配置的 `states`：多状态能量、参数导数、公共项只算一次（2026-12-23） | 第一步 ✅ 已实施（2026-12-23）`experiments/2026-12-23_states/RESULTS.md` |
| [写一个自己的力模块](SDK_MODULE_GUIDE.md) | `molink sdk new / build / check` 与 `molink/module.hpp`（2026-12-23） | 第一步 ✅ `experiments/2026-12-23_sdk/RESULTS.md` |
| [运行中替换模块](DESIGN_2026-12-23_REPLACE_MODULE.md) | `molink.forces.replace.replace_module`、`MOLINKForce.replaceModule`（2026-12-23） | 第一步 ✅ `experiments/2026-12-23_replace_module/RESULTS.md` |
| [模块自己给参数导数](DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)、[按批算很多构型](DESIGN_2026-12-23_BATCH.md) | `MOLINKForce.addEnergyParameterDerivative`；`molink.jaxmlp.batch`（多帧、多状态；`MixedBatch` 混合体系）与 `States(batch=…)`（2026-12-23） | 第一步 ✅ `experiments/2026-12-23_derivatives_batch/RESULTS.md`；混合体系 `experiments/2026-12-23_lifecycle/RESULTS.md` |
| [模块身份、内部状态与换模型后的续跑](DESIGN_2026-12-23_MODULE_LIFECYCLE.md) | `molink.forces.lifecycle`、组合配置的 `replace`、ABI minor 3、`molink.units`（2026-12-23） | 第一步 ✅ `experiments/2026-12-23_lifecycle/RESULTS.md` |
| [中间量的 GPU 统计](DESIGN_2026-12-23_BUFFER_STATS.md) | `sdk/modules/buffer_stats/`、`molink.forces.buffer_stats`（2026-12-23） | 2080 Ti 验收通过（2026-12-23），[结果](../experiments/2026-12-23_regions_stats/RESULTS.md) |
| [MM → ML/MM 的自由能校正](DESIGN_2026-12-23_FREE_ENERGY.md) | `molink fe`（`molink/free_energy.py`）、补丁 `switch_region_mm`（2026-12-23） | 单元测试通过；TYK2 跑完，溶液腿没收敛 [结果](../experiments/2026-12-23_tyk2_fe/RESULTS.md) |
| [多时间步](DESIGN_2026-12-23_MTS.md) | `molink/mts.py`、补丁 `subtract_region_mm`（2026-12-23）、组合配置的 `mts`、与 λ 一起用（2026-12-24） | 5090 上隔 2 步快 20%，隔 3 步发散；`molink run` 接入 ✅ [结果](../experiments/2026-12-24_mts_run/RESULTS.md)；与 λ 一起用 ✅ [结果](../experiments/2026-12-24_mts_lambda/RESULTS.md)；恒压与 4080 测速 ✅ [结果](../experiments/2026-12-25_mts_npt/RESULTS.md) |
| [二阶导数](DESIGN_2026-12-24_SECOND_DERIVATIVES.md) | `molink/jaxmlp/hessian.py`、`molink/forces/hessian.py`（2026-12-24） | 接真实插件验收通过（pair_mlp、MACE），[结果](../experiments/2026-12-24_hessian/RESULTS.md)；4080 上每个方向 0.63 ms |
| [12 月 3 日后续施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md) | 续跑修复、KERNELCRAFT CSE 与实际偏置、HamiltonianIR 力模块准入、联合验收 | 续跑两处已修 `experiments/2026-12-07_resume_fixes/`；H2、KERNELCRAFT CSE 与可更新表、底座 P0–P6.3 已做（P3.4、P4.2 没做，P3.5 建议不做），P8、P9、P11–P14 各做了第一步，P15、P16 的第一步和 P13 稀疏近邻 2080 Ti 通过，P20 已接进 `molink run`，P10 多 GPU 不做。12-24 起的施工顺序见 [NEXT_STEPS_2026-12-24](NEXT_STEPS_2026-12-24.md) |
| [路线 B 详细设计](DESIGN_2026-12-03_CUEQ_ROUTE_B.md) | cuEquivariance 经 JAX 导出、在 OpenMM 进程内执行 | B0–B3 完成，已提交 |
| 路线 B 实验 | [cueq 探针与正式路径](../experiments/2026-12-03_cueq_probe/RESULTS.md)、[MACE JAX 移植](../experiments/2026-12-03_mace_jax/RESULTS.md)、[host-b 三臂计时](../experiments/2026-12-04_mace_fulda/RESULTS.md)、[首次启动加速](../experiments/2026-12-04_cueq_cache/RESULTS.md)、[pair_radial 每步削减](../experiments/2026-12-07_mace_pair_radial/RESULTS.md) | 5090：cueq 1.914 → 1.785 ms/步（pair_radial）；首个 Context 10–17 s |
| [A/B 施工方案](PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md) | A：JAX 势 + KERNELCRAFT bias 同 Context；B：cuEquivariance | A0–A4 已取证（`experiments/2026-11-27_jax_kc_combo/`），A3 判据与 A4 融合净开销待验证；B 见上 |
| `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` | JAX 作为 MLP 底座（openmm-torch 替代品） | ✅ 7 项全部完成（`experiments/2026-11-25_jaxmlp_base/`、`2026-11-25_jaxmlp_fulda/`） |
| `docs/PLAN_2026-11-22_MD2_FOUNDATION.md` | M-D 第二段代码基础 D1–D6 | ✅ 完成 |
| `docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` | JAXPBSA 准入 → 运行 → 退出 | ✅ 完成 `experiments/2026-11-18_h1_jaxpbsa_admission_probe/` |
| `docs/PLAN_2026-11-25_KC_CVPATH.md` | 让 KERNELCRAFT 连 cvpath 一起算（评估） | Claude 起草，建议先不做（收益上限推算 1–2 %）【用户是否审过未核实】 |
| `experiments/2026-11-27_boundary_binary/RESULTS.md` | 段边界二进制帧、`tables_<step>.npz`、B6 表分段更新 | C1–C3 已合入；B6 独立构建已测 |
| `experiments/2026-11-27_resume_divergence/RESULTS.md` | 直接跑对续跑不逐位相同 | 纯 OpenMM 可复现，与 MOLINK 无关 |
| `docs/CONTRACT_v0.3_DRAFT.md`、`docs/CONTRACT_v0.3_ES_DRAFT.md`、`docs/OPENMM_ES_REQUIREMENTS.md` | 契约 v0.3 设备层字段；openmm-ES 走 `periodic_update` 的补洞与需求（11-02） | 部分实现（`periodic_update` 校验、runtime）；v0.3 其余字段未实现【是否仍有效未核实】 |

## 3. 定位、论文、决策

| 文件 | 内容 |
|---|---|
| `docs/PAPER_DRAFT_v6.md` | **当前论文草稿（2026-12-24）**：按三条贡献重排（可重链接的模块运行时、跨模块 GPU 计算优化、统一的 Hamiltonian 计算底座），补入 12-07 到 12-24 的结果 |
| `docs/PAPER_DRAFT_v5.md` | 上一版（2026-12-06），留作记录，v2–v5 的改动记录在它的文件头。v0、v2–v4 已存档 |
| `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` | 项目定位与论文主线（11-07 两层口径；11-17 顶部 v2 更新块） |
| `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md` | 三层分工（方向 2026-11-17 用户确认；接口细节待定） |

## 4. 测试入口

- molink：`openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`（2026-12-25：505 passed，在 180 上约 5 分钟，`experiments/2026-12-24_mts_lambda/unit_all.sh`；2026-12-23 下午：462 passed，`experiments/2026-12-23_regions_stats/tests/`；每个文件一个进程、10 路并行约 6 分钟，最慢的是 `test_doctor.py`，4.4 分钟）。
- HamiltonianIR：在 `physics/hamiltonianir/` 里 `JAX_PLATFORMS=cpu …/openmm_dev/bin/python -m pytest -q -p no:cacheprovider`（2026-12-23：305 passed，`experiments/2026-12-23_regions_stats/tests/HIR.log`）。
- KERNELCRAFT：`bash experiments/2026-12-22_jacobi/run_kc.sh new -m pytest -q -p no:cacheprovider <repo>/compiler/kernelcraft/tests`（要 GPU；库 `build/kernelcraft-20261222j`，ABI 16，sm_75 / 86 / 89 / 120；2026-12-22：471 passed、2 skipped）。`build/kernelcraft`（ABI 10）、`build/kernelcraft-abi11` 保留不动（用户 2026-11-22："10的一套11 的一套"）。
- GPU 验收：`experiments/2026-12-22_regression/regress_fulda.sh`（5090）、`experiments/2026-12-24_regression/regress.sh`（181；最新构建 2026-12-24 全部通过，[结果](../experiments/2026-12-24_regression/RESULTS.md)）。
- 全部二进制一次编齐：`scripts/build_all.sh <tag>`；运行前检查：`molink doctor`。

## 5. 并入的项目

`projects/openmm-kokkos/`（原仓 `<home>/openmm_kokkos` 冻结）、`physics/hamiltonianir/`（原仓 `<home>/HamiltonianIR` 冻结）、`projects/hdex/`（H-DEX Core，状态见 `<home>/H-DEX/STATE.md`）；说明 `projects/README.md`。

## 6. 待做（用户点名，未开工）

### 6.1 cuPotential 挂接（2026-11-17 立项）

NVIDIA cuPotential：https://github.com/NVIDIA/cuPotential（v0.3.5，early access）。

用户原话（2026-11-17）：
- "我们 可以拿这个东西 来测项目和吸收技术"
- "1 和我们互补 2 正好认为 作为插件 可以做实验 他作为插件如何如何  然后（嗯 如何 解决 叫做不同版本兼容关系是加兼容层还是怎么搞 我没想好"
- "然后host-b 是的 我们181 183 是属于上古 不被驱动支持的东西了"；"好了  host-b 是 新的驱动"
- "等等。。。 这个可以挂上钩"
- "我们这个项目挂到todo里面  然后之后我要干这个项目"

**2026-12-22 更新**：用户自己的分支在 `<home>/cuPotential`（`0.3.5+openmm86`，对应 OpenMM 8.6.x、Python 3.14、CUDA 13.4；交接见该仓 `docs/handoff-openmm852.md`）。它的 `nv.NonbondedForce` 本身是 OpenMM Force，不经 `abi.module` 也能加进 System；和 MOLINKForce 放在同一个 Context 里没有试过。用户原话（2026-12-22）："cuPotential  我们 自己 做了一个分支"、"你可以 借用参考。。。 然后呢。。。 我之后写一个 8.5 的 版本 你不要着急。。。 然后呢？"

已核实（2026-11-17，本机命令）：host-b RTX 5090 驱动 615.71.09（满足 ≥ R615）；181 驱动 580.196.07（580xx 分支，达不到 R615）；`openmm_dev` 带 cudart 12.9，`openmm_8.6_dev` 带 CUDA 13 系 cuFFT（libcufft.so.12）、env 内无 libcudart。

外部资料【未核实：子 agent 读 NVIDIA 文档与 LICENSE 后转述，未逐字核对】：
- 它管 LJ / PME / bonded / 自定义径向势（Lepton 表达式 → NVRTC + nvJitLink 链进邻居遍历）；KERNELCRAFT 管 CV 融合、不碰 LJ——两者互补。
- 自带 OpenMM 插件要 OpenMM 8.4 + Python 3.12 + CUDA 13.4；另有纯 C API `libcupo.so`（不透明句柄，调用方给 stream 和全部 device 内存，自建 cell list）。
- 力输出为 device int64 定点（2^32）、x/y/z 分平面、累加不清零；坐标 FP32；能量 FP64。
- 许可证：`libcupo.so` 与头文件为 NVIDIA 专有闭源（LICENSE-cupo.txt），禁止反编译（2.3）；**未经 NVIDIA 书面许可不得公开 benchmark / 性能结果（2.12）**；OpenMM 插件源码为 Apache-2.0。

开工时要做的（未排序）：挂接方式定稿；能否在 OpenMM 的 CUDA context 里跑；CUDA runtime 版本；替换 `NonbondedForce` 的准入（HamiltonianIR）；论文用数前的 NVIDIA 许可。

#### 未确认（Claude 推断）
- 经 `abi.module` 写一层薄模块调 `libcupo`，可不依赖 OpenMM 8.4、不往生产环境装包——即"兼容层就是 abi.module"。未写代码、未验证。
- 它的力格式与 OpenMM CUDA 内部力缓冲区相同（凭记忆）；走 `abi.module` 要转 float32，多一次转换、力降到 FP32。
- 物理项被它加速后，CV 开销占比上升，KERNELCRAFT 融合收益应更明显。未测。

### 6.2 openmm-ES 交来的公共执行底层 M-A～M-D

来源：openmm-ES 窗口 2026-11-20 的需求清单，全文在 `<home>/openmm-ES/docs/design_cvgraph.md` §0.2、§0.3。用户原话（2026-11-20，对 MOLINK 窗口）："这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"。11-20～11-23 的对表与进度流水账已移到 `docs/archive/docs/INDEX_LOG_2026-11.md`。

| 项 | 内容 | 现状 |
|---|---|---|
| M-A | abi.module / MOLINKForce 层原生 CUDA Graph | 不做：MOLINK 发射不在关键路径，每步最多省约 2 µs（<1.5%）`experiments/2026-11-20_ma_launch_share/`；openmm-ES 同意（对方告知） |
| M-B | 一个 MOLINKForce 挂多个 abi 模块，共享 gather / scatter / 邻居表 | 已实现，真实双模块 mixed / double 对拍逐位相同；single、5090 性能未测。应用侧接入见 [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md) |
| M-C | 跨 Force 共用邻居表 | 由 M-B 在同一 Force 内覆盖 |
| M-D | KERNELCRAFT 依赖图、CSE、融合编译经 abi.module 接进 MOLINKForce | 宿主接入、三方选择、二面角算子已实测（见 §1 SEAM 行）；CSE lowering 已做（ABI 13、16） |

留在 openmm-ES：S1 / S2 / S4 / S6、计划报告、CV 语义与 contract、R5 切换。
