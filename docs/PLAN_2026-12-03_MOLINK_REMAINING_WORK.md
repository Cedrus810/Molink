# MOLINK 后续施工清单（2026-12-03）

## 当前分工与施工顺序（2026-12-16）

**所有增强采样问题归 openmm-ES，MOLINK 负责通用底座。** 下文保留原计划和实验记录，旧条目涉及增强采样的部分按此分工移交。

| 归属 | 工作与验收 |
|---|---|
| openmm-ES | CV 定义、组合语言、CVGraph 到通用接口的适配、偏置与采样算法、沉积时序、方法状态的含义与兼容性、科学验证、重加权和应用性能对照。 |
| MOLINK | 模块 ABI、加载与准入、通用计算图编译与 GPU 执行、表更新、调度、状态持久化和恢复、JAX 与厂商算子接入。用通用模块和故障注入验证接口。 |

例如，openmm-ES 决定哪些步必须更新以及状态应包含什么。MOLINK 按调用方给出的步号执行，确保更新、输出和恢复点一致。已有 CV 算子、`kernelcraft_region` 和本地 `TableMetaD` 保留兼容和回归用途。增强采样功能与方法缺陷统一交给 openmm-ES，MOLINK 只处理其中可复现的通用底座问题。

建议按以下顺序推进底座。

1. **续跑保护**。先处理 `molink run` 在状态文件存在而 checkpoint 缺失时重写输出的问题。验证 checkpoint、模块状态和步号后再改动已有文件。缺失、损坏、错配的故障注入都应保留原输出。
2. **通用执行接口**。验证多模块的参数与表更新、异步生效、错误回传和联合恢复，让调用方可独立指定更新和报告边界。
3. **编译与部署**。推进通用公共子表达式消除、融合选择、设备资源共享和 JAX 模块构建一致性。

### 底座 TODO（2026-12-16，建议顺序）

以下用通用力模块和测试驱动验收。下方 §1–5 保留原始问题、实验与历史计划。

| 顺序 | 工作 | 完成条件 |
|---|---|---|
| P0.1 ✅ 2026-12-16 | `molink/cli.py` 的恢复保护（已做，见 [`experiments/2026-12-16_resume_guard/RESULTS.md`](../experiments/2026-12-16_resume_guard/RESULTS.md)） | 状态指向缺失文件时明确失败。先验证所有恢复输入，再改写输出。对缺文件、步号错配、模块状态不匹配注入故障，确认原目录内容不变。 |
| P0.2 ✅ 2026-12-16 | CLI 和 SegmentRunner 共用恢复校验（已做：`runtime/resume_files.py`、`files` 记录、CLI identity.json；同上） | 新恢复点记录文件大小、摘要和模块身份。覆盖截断、同一步文件互换与写入中断，旧格式按可用字段校验并标明限制。 |
| P0.3 ✅ 2026-12-16（CLI 与 SegmentRunner），2026-12-22（SidecarRunner） | 通用事件调度（已做：`runtime/events.py`、`molink run` 的 schedule；SegmentRunner 的 `schedule=`；续跑时调度写进身份比对，改了就拒绝。见 [`experiments/2026-12-16_resume_guard/RESULTS.md`](../experiments/2026-12-16_resume_guard/RESULTS.md)、[`experiments/2026-12-16_schedule_protocol/RESULTS.md`](../experiments/2026-12-16_schedule_protocol/RESULTS.md)） | 调用方分别指定更新、报告和保存步号。用 100、60、250 步三个周期测试，跑到 600 步，在第 175 步中断续跑，核对更新无遗漏、无重复、同一步事件顺序一致。单独标记中断产生的额外快照。 |
| P1.1 ✅ 2026-12-16（KERNELCRAFT 模块） | 模块生命周期与多 Context 隔离（已做：每实例守卫标志、commit_checks 作用域；jax_mlp 的检查同日稍后也已按 Context 隔离，见 [`experiments/2026-12-16_build_unify/RESULTS.md`](../experiments/2026-12-16_build_unify/RESULTS.md) §2。见 [`experiments/2026-12-16_multi_context/RESULTS.md`](../experiments/2026-12-16_multi_context/RESULTS.md)） | 检查本地方法及提交前检查的注册与释放。两个 Context 交错运行，注入一侧初始化失败、设备报错或销毁，验证另一侧参数、表和检查不受影响。 |
| P1.2 ✅ 2026-12-16（单 Context） | B6 与多模块更新（已做：B6 构建，多表、分段写入、同步 / 异步生效、续跑与整表对照逐字节一致；见 [`experiments/2026-12-16_b6_tables/RESULTS.md`](../experiments/2026-12-16_b6_tables/RESULTS.md)） | 覆盖多表、局部更新、同步与异步生效步号，恢复后与全表更新对照。 |
| P1.3 ✅ 2026-12-16（2080 Ti） | KERNELCRAFT 共享计算（已做：tsh 标定、`torsion_cse="auto"`、选择与求值次数进 explain、未标定回退；修了 cost.select 大组卡死。四个规模上自动选择与实测一致；见 [`experiments/2026-12-16_kc_cse_auto/RESULTS.md`](../experiments/2026-12-16_kc_cse_auto/RESULTS.md)） | 在现有 cost model 中加入共享模板候选，记录选择理由和实际求值次数。与强制选择各模板的数值及计时对照，未标定设备保留回退。 |
| P1.4 ✅ 2026-12-16（host-a） | 模块准入与部署（已做：H2 策略 v4，加了与能量常数无关的能量检查；记录实际加载的库 / 导出 / 设备；错误构建、换库、容量溢出都能拦下；见 [`experiments/2026-12-16_admission_loaded/RESULTS.md`](../experiments/2026-12-16_admission_loaded/RESULTS.md)） | H2 加入对能量常数平移不敏感的能量差检查。记录实际加载库、ABI 和设备，用错误构建与 JAX 容量溢出验证拦截。 |

### 下一阶段：跨模块计算与异构执行（2026-12-16）

用户 2026-12-16 转来复核意见，并说“同意吧 继续往下干 我负责 之后的 git问题”。复核里的施工顺序原文：“修掉续跑配置漏洞 → 完成 SegmentRunner 调度 → GPU buffer 共享 → 模块依赖图 → 自动异步执行 → 跨模块编译优化。”前两步已经做完（P0.3 一行）。

| 编号 | 工作 | 状态 |
|---|---|---|
| P3.1 | 模块间 GPU buffer 共享接口 | ✅ 2026-12-16（[设计](MODULE_DATAFLOW_DESIGN.md)、[结果](../experiments/2026-12-16_module_dataflow/RESULTS.md)） |
| P3.2 | Producer–Consumer 模块依赖图 | ✅ 2026-12-16（同上；单 stream 拓扑序） |
| P3.3 | 自动生成 CUDA stream 与 event 调度 | ✅ 2026-12-16（`setConcurrentModules`；结果与单 stream 逐位相同；冒烟：4 个独立模块每步 −34% / −39%，偏有利的情形） |
| P3.4 | 跨模块公共计算复用 | |
| P3.5 | CUDA Graph 捕获与重放 | 建议先不做（2026-12-22）：分模块计时显示，5090 上两个 pair_mlp 2448 原子每步 735 µs，其中 704 µs 是力评估的 GPU 时间，剩下 31 µs 还包含积分；JAX 模型内部已经在用 CUDA Graph。只有 KERNELCRAFT 小区域的情形没测 |
| P3.6 | 共享缓冲的物理语义契约（复核 2026-12-16：生产者 cutoff 0.4 / 模型 0.5 时不报错地漏算） | ✅ 2026-12-16（`molink_module_buffer_contract` + 插件比对；[结果](../experiments/2026-12-16_shared_edges/RESULTS.md) §5） |
| P3.7 | 完整的 module_graph 入口（assert 副作用、concurrent_modules、邻居表、未知键报错） | ✅ 2026-12-16（同上） |
| P3.8 | 多模块错误传播与提交前检查 | ✅ 2026-12-16（按导出符号自动给 tag 并登记；溢出在写输出之前拦下） |
| P3.9 | XML、恢复、配置一致性 | ✅ 2026-12-16（修了以 `"}` 结尾的 config 经 XML 存读后不报错地损坏） |
| P3.10 | 负向测试：cutoff 不一致、原子集合不一致、边表长度不一致、生产者没有契约 | ✅ 2026-12-16 |
| P3.11 | 共享边数据的同源（`edge_set`）与梯度汇总（`reduce: once`）契约（复核 2026-12-22：两套边表交叉连接时不报错，力是错的） | ✅ 2026-12-22（旧构建上六种错接都能跑出错误的力，新构建都在建 Context 时拒绝；[结果](../experiments/2026-12-22_edge_provenance/RESULTS.md)） |
| ABI v1 | 统一状态检查、能力自报、高精度力、维里与每原子能量（[设计](DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md) S1–S4） | ✅ 2026-12-22（旧模块库照常运行；高精度力只有探针实现；真实模型的维里见 P5.6；[结果](../experiments/2026-12-22_abi_v1/RESULTS.md)） |
| P4 | ML 模块通用化：MACE 适配器进 SDK、厂商 custom-call 加载接口、多模型共享邻居表与几何特征、产物设备兼容与缓存 | 拆成 P4.1–P4.6。MACE 适配器与厂商库清单 ✅ 2026-12-22（`molink/jaxmlp/models/mace.py`、`molink/jaxmlp/vendor.py`；[结果](../experiments/2026-12-22_compose/RESULTS.md) C5）；显存检查见 P5.5；共享几何特征（P4.2）没做 |
| P4.4 | DPA4、MACE 接入共享边表 | ✅ 2026-12-16（模型代码不改，加 `--shared-edges` 导出；5090 上正确性通过；共享边对重模型只省 1–2.5%；补测 X2c 后确认：并发的收益与共享无关，开并发后 DPA4 / MACE 上共享不再有收益，pair_mlp 2448 原子时仍省 26%；[结果](../experiments/2026-12-16_shared_edges/RESULTS.md) §6、§7） |
| P4.1 / P4.3 | 共享边向量、跨模块梯度传播 | ✅ 2026-12-16（edge_builder 前向写边向量 + 反向定点汇总；jax_mlp `shared_vec`；与对坐标求导的结果在噪声内一致，开并发前后逐位相同；5090 上 pair_mlp 2448 原子两个模型 −49%；DPA4 / MACE 开并发时分别 −1.5% / −3.2%，验收 ALL PASS；[结果](../experiments/2026-12-16_shared_edges/RESULTS.md) §8） |
| P4.5 | 不同 cutoff 模型共享边表 | ✅ 2026-12-22（[结果](../experiments/2026-12-22_compose/RESULTS.md)） |
| P4.6 | `molink.compose`：声明式组合、建 Context 前核对契约、自动决定共享与并发 | ✅ 2026-12-22（5090 上轻、重两种负载都选中人工最优；[结果](../experiments/2026-12-22_compose/RESULTS.md)） |
| P4.2 | 共享径向基等更重的几何特征 | 没做 |
| P2.1–P2.5 | KERNELCRAFT：通用计算图 CSE、中间张量生命周期与显存复用、共享计算候选纳入融合划分、多架构自动标定、计划缓存失效 | ✅ 2026-12-16（ABI 16 `kc_tpl_cv_group`：九种 CV 同一 CV 只算一次；二面角共享模板与 cv_torsion_bias 并入都进了划分搜索；力区域 scratch arena；cvg / cvb 标定与通用缺项重标；计划缓存逐字段比对。三个选项默认关。真 OpenMM 2080 Ti / 5090 ALL PASS，18 个算子每步快约 2.2 倍；cost model 选对，但组 CV 的绝对预测差两个数量级（没单独标定）；[结果](../experiments/2026-12-16_kc_p2/RESULTS.md)） |
| P2.6 | RMSD / 路径 CV 的 Jacobi 提速 | ✅ 2026-12-22（约 7 倍；[结果](../experiments/2026-12-22_jacobi/RESULTS.md)） |
| P5.1 | `molink doctor`、`scripts/build_all.sh`、构建清单 | ✅ 2026-12-22（[结果](../experiments/2026-12-22_substrate/RESULTS.md)） |
| P5.2 | 分模块 GPU 计时 `MOLINKForce.setProfiling` | ✅ 2026-12-22（关着无开销；[结果](../experiments/2026-12-22_substrate/RESULTS.md)） |
| P5.3 | 多副本联合恢复点 `molink/runtime/ensemble.py` | ✅ 2026-12-22（H-DEX 还没接；[结果](../experiments/2026-12-22_substrate/RESULTS.md)） |
| P5.4 | 声明式 System 补丁 `molink/system_patch.py` | ✅ 2026-12-22（[结果](../experiments/2026-12-22_substrate/RESULTS.md)） |
| P5.5 | 启动前显存检查 `molink/runtime/memory.py` | ✅ 2026-12-22（[结果](../experiments/2026-12-22_substrate/RESULTS.md)） |
| P5.6 | 真实 JAX 模型给维里与每原子能量，`molink run` 写 `virial.csv` | ✅ 2026-12-22（pair_mlp、DPA4、MACE，2080 Ti 和 5090；MACE 含 cueq 版；[结果](../experiments/2026-12-22_virial/RESULTS.md)） |
| P6.0 | Hamiltonian 组合与归约层：模块权重、只观测的模块、力分歧（[设计](DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)） | ✅ 2026-12-22（平时每步无额外开销；[结果](../experiments/2026-12-22_reduction/RESULTS.md)） |
| P6.1 | 多模型集成：平均力驱动、力分歧记录、按阈值存构型（[用法](DESIGN_2026-12-22_COMMITTEE.md)） | ✅ 2026-12-22（2080 Ti 与 5090；[结果](../experiments/2026-12-22_committee/RESULTS.md)） |
| P6.2 | 局部原子映射与 ML/MM（[用法](DESIGN_2026-12-22_REGION_MODEL.md)） | ✅ 2026-12-22（2080 Ti 与 5090；水中丙氨酸二肽、TYK2–ejm_31；共享边没做；[结果](../experiments/2026-12-22_region/RESULTS.md)） |
| P6.3 | 复核 2026-12-23 指出的三处：能量矩阵的 NaN 污染、参数导数漏项、同组多项统计互相覆盖 | ✅ 2026-12-23（[结果](../experiments/2026-12-23_reduction_fixes/RESULTS.md)） |
| P8 | 多 Hamiltonian 执行：多状态能量、参数导数、公共项复用、能量矩阵（[设计](DESIGN_2026-12-23_STATES.md)） | 第一步 ✅ 2026-12-23（2080 Ti；[结果](../experiments/2026-12-23_states/RESULTS.md)）。模块自己给 dE/dλ 见 P12，按批算见 P13。没做：H-DEX 接入 |
| P9 | 独立模块开发 SDK：模板、自动构建、契约生成、正确性验收（[用法](SDK_MODULE_GUIDE.md)） | 第一步 ✅ 2026-12-23（`molink sdk new / build / check`，2080 Ti；[结果](../experiments/2026-12-23_sdk/RESULTS.md)）。每粒子参数和表（`module_graph` 的键、`--kind particles` 模板）✅ 2026-12-24（2080 Ti；[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）。没做：邻居表 / 共享缓冲模块的模板，独立安装包 |
| P10 | 多 GPU 执行（12-23 第一份复核意见列出） | 不做。用户 12-23："我没 多 gpu。。。" |
| P11 | 动态模块替换：运行中换模型、重新加载参数、状态迁移（[设计](DESIGN_2026-12-23_REPLACE_MODULE.md)） | 第一步 ✅ 2026-12-23（`MOLINKForce.replaceModule`，换不成时旧模块照常；2080 Ti；[结果](../experiments/2026-12-23_replace_module/RESULTS.md)）。内部状态迁移与 `molink run` 按步号替换见 P14 |
| P11.1 | 第二份复核意见指出的两处：续跑交换导数列、只观测的模块替换时没试算 | ✅ 2026-12-23（[结果](../experiments/2026-12-23_derivatives_batch/RESULTS.md)） |
| P12 | 参数微分：模块自己给 dE/dλ、导数归约（[设计](DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md)） | 第一步 ✅ 2026-12-23（`MOLINKForce.addEnergyParameterDerivative`，ABI minor 2；2080 Ti；[结果](../experiments/2026-12-23_derivatives_batch/RESULTS.md)）。没做：对网络参数的梯度、DPA4 / MACE 适配器里的 λ |
| P13 | 按批求值：多帧、多状态（[设计](DESIGN_2026-12-23_BATCH.md)） | 第一步 ✅ 2026-12-23（`molink.jaxmlp.batch`、`States(batch=…)`；2080 Ti；[结果](../experiments/2026-12-23_derivatives_batch/RESULTS.md)）。P13.2 里的混合体系（`MixedBatch`）✅ 2026-12-23（[结果](../experiments/2026-12-23_lifecycle/RESULTS.md)）。稀疏近邻（`molink/jaxmlp/neighbors.py`）和换组成不重编（`MixedBatch(reserve=…)`）✅ 2026-12-23（2080 Ti；[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）。没做：MM 按批、不 import jax 的批量执行 |
| P14 | 模块身份与生命周期：每个 Context 各自的身份、内部状态的存取与迁移、`molink run` 按步号换模型与续跑（[设计](DESIGN_2026-12-23_MODULE_LIFECYCLE.md)） | 第一步 ✅ 2026-12-23（插件 `df-20261223c`，ABI minor 3；2080 Ti；[结果](../experiments/2026-12-23_lifecycle/RESULTS.md)）。没做：`SegmentRunner` / `SidecarRunner` 的恢复点存模块状态（要先通知 openmm-ES） |
| P14.1 | 第三份复核意见指出的两处：换模型后按批算仍用旧模型、按批算丢坐标单位 | ✅ 2026-12-23（[结果](../experiments/2026-12-23_lifecycle/RESULTS.md)） |
| P15 | 通用观测数据流：中间量订阅、GPU 统计归约、异步输出（12-23 第二份复核意见列出；第一份里叫 P12"通用计算观测框架"；[设计](DESIGN_2026-12-23_BUFFER_STATS.md)） | 第一步 ✅ 2026-12-23（2080 Ti；[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）：共享缓冲的 GPU 统计，已接进组合配置和 `molink run`。没做：时间序列、后台写盘 |
| P16 | 区域计算通用化：多区域、重叠区域、共享几何（12-23 第二份复核意见列出；[设计](DESIGN_2026-12-22_REGION_MODEL.md)） | 第一步 ✅ 2026-12-24（2080 Ti；[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)）：重叠区域的容斥权重、几个区域共用边表 |
| P17 | MM → ML/MM 的自由能校正：区域内 MM 的 λ 开关、窗口配置、TI / MBAR（[设计](DESIGN_2026-12-23_FREE_ENERGY.md)） | 第一步 2026-12-23 单元测试通过。TYK2–ejm_31 两条腿 2026-12-25 跑完，溶液腿没收敛（[结果](../experiments/2026-12-23_tyk2_fe/RESULTS.md)） |
| P18 | 蛋白残基进 ML 区域：切断共价键时补链接 H（[设计](DESIGN_2026-12-22_REGION_MODEL.md)） | 第一步 ✅ 2026-12-24（二肽侧链甲基，2080 Ti；[结果](../experiments/2026-12-24_links/RESULTS.md)）。第二步 ✅ 2026-12-24：`region.peptide_atoms`，TYK2 的整个残基，两处、三处切键（2080 Ti；[结果](../experiments/2026-12-24_residue/RESULTS.md)）。没做：切断处对照 QM、二硫键 |
| P18.1 | 复核指出：按坐标的模型里，跨盒子边界的键链接 H 方向会反 | 2026-12-23 已改成最小镜像，加了跨边界的测试，通过 |
| P19 | 动态区域管理：运行中换 ML 区域（12-23 第四份复核意见列出，P19–P23 同） | 没做 |
| P20 | 多时间步执行（[设计](DESIGN_2026-12-23_MTS.md)） | 第一步 ✅ 2026-12-23：5090 上隔 2 步快 20%，隔 3 步发散。接进 `molink run`（组合配置的 `mts`）✅ 2026-12-24（2080 Ti；[结果](../experiments/2026-12-24_mts_run/RESULTS.md)）。1 ns NVE 两个起点稳定，漂移比常规 ML/MM 大 14–17%（3090）。与 λ 一起用 ✅ 2026-12-24（2080 Ti；[结果](../experiments/2026-12-24_mts_lambda/RESULTS.md)）。恒压 100 ps 与常规 ML/MM 一致，4080 上隔 2 步快 44% ✅ 2026-12-25（[结果](../experiments/2026-12-25_mts_npt/RESULTS.md)） |
| P21 | 通用模型导出后端：PyTorch AOT、ONNX、原生 CUDA | 没做 |
| P22 | 响应与二阶微分：HVP、力常数、混合导数（[设计](DESIGN_2026-12-24_SECOND_DERIVATIVES.md)） | 第一步 2026-12-24：Hv、多模块加权、区域与链接原子、∂F/∂λ、批量与矩阵自由算子；接真实插件验收通过（pair_mlp、MACE 的 ML/MM；[结果](../experiments/2026-12-24_hessian/RESULTS.md)）；jax 在 4080 上成批算每个方向 0.63 ms ✅ 2026-12-25。没做：DPA4、对网络权重的导数、不带 jax 在 MD 进程里算 |
| P23 | 独立轨迹计算引擎 | 没做；按批算（P13）已有一部分 |

## 1. 续跑正确性

> **2026-12-07 已修**（两项都按下文做法；旧代码上复现、新代码回归通过；提交 `01f86f2`）：见 [`experiments/2026-12-07_resume_fixes/RESULTS.md`](../experiments/2026-12-07_resume_fixes/RESULTS.md)。

### 共享 runtime 的 `resume_from`

回退到较旧恢复点时，`SegmentRunner._start()` 先删较新快照并覆盖 `state.json`。若旧恢复点引用的 Sidecar 表缺失，加载报错，原来的恢复点也已丢失。12 月 3 日复核时，源码仍是这个顺序。 [故障记录](archive/handoffs/HANDOFF_2026-11-30.md) · [段循环](../molink/runtime/segment.py) · [Sidecar 恢复](../molink/runtime/sidecar_runner.py)

先校验目标状态、身份、OpenMM checkpoint 及步数，并读取 Sidecar 引用的数组。验证通过后再切换恢复点、截断输出并清理较新快照。回归覆盖旧 `.npz` 缺失和损坏、旧 `.chk` 无法加载，以及旧 JSON 和新版数组格式的正常回退。注入错误后，从原有较新恢复点再跑一次，确认状态和输出仍可用。

### `molink run` 的 `force_provider`

CLI 每段覆盖同一个 `checkpoint.chk`，随后才发布 `state.json`。两次写入之间中断，旧步数会指向新 checkpoint。恢复后 CLI 使用 JSON 步数推进并标记输出。 [CLI 入口](../molink/cli.py) · [现有 CLI 回归](../tests/test_run.py)

本轮用公开 CLI 在临时目录运行 `demo_harmonic`，平台为 OpenMM Reference，步长 0.002 ps，报告间隔 50 步。

1. 先跑到第 50 步，再续到第 100 步。在第 100 步的 `checkpoint.chk` 替换后，对发布 `state.json` 的 `os.replace` 注入一次 `OSError`。
2. 确认 `state.json` 仍记录第 50 步。撤掉注入后，再次运行 `--resume --total-steps 100`。
3. 恢复作业的 CSV 最后一行标记 `100`，时间为 `0.300000 ps`，能量与连续作业第 150 步逐项相同。连续作业第 100 步的时间是 `0.200000 ps`。

复用按步编号的 checkpoint 写入方式，由最后发布的状态文件指向完整 checkpoint。恢复后先核对 Context 步数，再截断 CSV。兼容步数一致的旧版单文件 checkpoint，并对错配给出明确诊断。用故障注入验证中断后再次恢复，步数、时间和能量均与连续作业一致。 [共享 checkpoint 写入](../molink/runtime/segment.py)

## 2. KERNELCRAFT 共享计算与实际偏置

宿主 `abi.module` 接线、融合发射、后端三方选择，以及二面角和 sin/cos 算子已有实现和实测。当前 CSE 结果只写进 `explain`。示例有 20 次二面角请求、8 个唯一项，执行计划仍计算 20 次。 [宿主与算子记录](KERNELCRAFT_OPENMM_SEAM_DESIGN.md) · [计划生成](../compiler/kernelcraft/runtime/force_region.py)

1. **实现 torsion CSE lowering。**（**2026-12-08 已做，默认关闭**：共享模板 ABI 13，结果对；2080 Ti 上小规模（C2）比 batch 慢、成员上百后快 2.4 倍以上，自动选择要接 cost model；见 [`experiments/2026-12-08_kc_torsion_cse/RESULTS.md`](../experiments/2026-12-08_kc_torsion_cse/RESULTS.md)。） 让共享几何计算在计划里只求值一次，供各 sin/cos 和偏置消费者使用，保留各自的参数、求导和力累加。验收时检查实际计划中的求值次数，对拍逐项能量、总力和改参后的结果。
2. **选一个实际作业接入可更新表偏置。**（**2026-12-15 算子已做**：ABI 15 `cv_torsion_table_bias`，二面角 1D / 2D 周期样条，语义同 OpenMM Continuous{1,2}DFunction，系数与 SplineFitter 逐位相同；OpenMM 里读 MOLINKForce 运行期表，真 OpenMM 对拍 PASS；已接作业：`SegmentRunner(local_tables=…)` 边界提交、表随 checkpoint 存取，续跑逐位一致；host-b 本地 MetaD 整作业比无偏置多 KERNELCRAFT +8.8%、OpenMM 原生 +12.2%；见 [`experiments/2026-12-15_kc_table_bias/RESULTS.md`](../experiments/2026-12-15_kc_table_bias/RESULTS.md)。） 明确插值、周期和越界语义，复用宿主表更新接口，验收新表何时生效、续跑能否恢复相同表和偏置状态。首个作业采用融合、不融合、OpenMM 原生三臂都能等价表达的配置。P2 `cvpath` 的评估估计收益约占整步 1–2%，尚无实测。后续 CV 需求与作业接入由 openmm-ES 负责。 [cvpath 评估](PLAN_2026-11-25_KC_CVPATH.md)
3. **补宿主边界。**（**2026-12-09 已做**：ABI 14，模块支持 OpenMM 约化三斜盒，真 OpenMM 对拍 PASS；设备守卫标志放映射内存，下一次评估报错 + 提交前检查 `molink_kc_check_device_error`；正常路径 +1.1 µs/步（64 原子最坏情形，180）；见 [`experiments/2026-12-09_kc_host_boundary/RESULTS.md`](../experiments/2026-12-09_kc_host_boundary/RESULTS.md)。） 当前模块只支持正交盒，设备端错误状态也还需要传回。三斜盒支持需对拍周期最小镜像和能量、力。设备错误回传需覆盖算子失败输入，并测量正常路径的额外开销。 [宿主源码](../compiler/kernelcraft/molink_module/kc_molink_module.cu) · [已记录的实现边界](PAPER_DRAFT_v5.md)

## 3. HamiltonianIR 力模块准入

> **2026-12-07 首例已做**（ADR-008，用户答"可以做起来"）：pair_mlp、DPA4 两例走通准入、登记、运行前核对、改实例拒跑；容差策略 v3 按两例两卡（2080 Ti、5090）校准。见 [`experiments/2026-12-07_h2_force_admission/RESULTS.md`](../experiments/2026-12-07_h2_force_admission/RESULTS.md)。

JAXPBSA observer 已走通登记、运行、退出和退出后拒跑。力模块入口目前通过 manifest 校验后直接 `attach`，仍缺力模块的声明和运行前核对。 [Observer 准入](../molink/observer/admission.py) · [力模块接入](../molink/forces/__init__.py) · [论文 H2](PAPER_DRAFT_v5.md)

- 先选一个现有力模块定义最小合同，覆盖能量和力的单位与容差、坐标及周期边界、能量零点，以及该模块作为附加项或替换项时与其余力项的关系。
- 复用现有登记和退出机制，将登记对象绑定到实际加载的 builder、模型及配置。在 CLI 和 Python 入口验证登记后可运行、身份变化时拒跑、退出后拒跑，以及既有力模块按原合同继续运行。
- 补 observer 登记入口与运行入口的身份核对。保留当前实例显式选择准入的行为。

## 4. 共享 runtime 和 JAX 底座收尾

- **R5。** openmm-ES 已调用共享 runtime。剩余工作是清理转发层，给 Sidecar 和多 walker 显式传 worker 配置，明确 method 的 `aux`、`metric` 读数需求，然后做 TorchForce 和 MOLINK 双后端崩溃恢复回归，核对完整作业输出、strict/async 和已有 checkpoint。 [R5 接口记录](RUNTIME_DESIGN.md) · [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md)
- **JAX 边容量溢出。**（**2026-12-08 已修**：提交前检查，负对照与计时见 [`experiments/2026-12-08_jax_overflow/RESULTS.md`](../experiments/2026-12-08_jax_overflow/RESULTS.md)；2080 Ti 性能差距那半句未做。） DPA4 边压实和延迟报错已有实现。异步回读允许报错前一两步使用截断的边。长跑前应防止受影响的输出和 checkpoint 被提交为有效结果。用小容量负对照覆盖报告边界和作业最后一步，并量化正常容量路径的开销。2080 Ti 上的性能差距先用同卡、同协议对照和 profiling 定位，再决定是否改 kernel。 [容量检查](../sdk/modules/jax_mlp/jax_mlp_module.cpp) · [边压实负对照](../experiments/2026-11-25_jaxmlp_base/RESULTS.md) · [5090 计时](../experiments/2026-11-25_jaxmlp_fulda/RESULTS.md)

## 5. 联合验收和论文证据

| 事项 | 下一步 |
|---|---|
| B6 分段表更新 | 固定支持 B6 的构建，核对部分更新边界、多表、多 Context、异步生效和恢复，再测完整作业成本。B6 独立测试和此前 50 ns 作业的构建按各自记录引用。 [B6 实验](../experiments/2026-11-27_boundary_binary/RESULTS.md) |
| 单 `MOLINKForce` composite | MOLINK 的 `addModule` 已有真实双模块对拍。openmm-ES 侧完成多分量接线后，比对能量、力、分量更新、续跑和完整作业墙钟。 [底层接口](MULTI_MODULE_FORCE_DESIGN.md) · [应用侧计划](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md) |
| JAX 势与 KERNELCRAFT 同 Context 示例 | 已验证接线、force group、改参与 checkpoint 读回。A3 用相同 checkpoint 和相同历史的重复续跑估计噪声。A4 在多个独立 Context 间交错运行，相同配置的 JAX-only Context 已观察到约 22 µs/步差异。 [A3/A4 结果](../experiments/2026-11-27_jax_kc_combo/RESULTS.md) |
| KERNELCRAFT 完整采样作业（论文 TODO[2c]） | **2026-12-15 已做（5090）**：PTP1B C2 的 20 个 CV，谐振拉伸偏置每 500 步更新、每 5000 步 checkpoint，100,000 步，5 轮交错、独立进程。作业墙钟比无偏置 base 多：融合 +5.4%（+11.4 µs/步），不融合 +51.1%，OpenMM 原生 +211%；三臂对拍 PASS；见 [`experiments/2026-12-15_kc_full_job/RESULTS.md`](../experiments/2026-12-15_kc_full_job/RESULTS.md)。原计划：固定体系、初态、CV、bias、更新和 checkpoint 频率，交错比较融合、不融合、OpenMM 原生。用三臂对拍确认等价，分别报告计划编译、启动、积分循环和作业总墙钟。 [整作业验收](archive/handoffs/HANDOFF_2026-11-30.md) |

cuPotential、自动资源调度、原生 CUDA Graph 和 v0.3 契约扩张保留在后续。 [项目索引](INDEX.md)
