# MOLINK：项目定位、设计语言与论文主线

记录日期：2026-11-07（Asia/Tokyo）。来源：本轮项目审查及随后关于“怎么向别人介绍、怎么写文章”的讨论。

> **2026-11-17 更新（v2 叙事；本文旧文作 11-07 记录保留，不整体改写）**：三层分工已定并落地代码——HamiltonianIR（物理准入 / 插件库，`physics/hamiltonianir/`，244 passed）+ MOLINK（接入·调度·资源底座，`molink/`，含 `observer/`）+ KERNELCRAFT（step 内 GPU 组合编译，`compiler/kernelcraft/`）（用户 2026-11-16 原话，ADR 草稿 `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md`；openmm-kokkos、HamiltonianIR 原仓均已并入并冻结）。本文通篇是 **两层口径**（只有 MOLINK 底座 + 应用层），与三层叙事冲突之处一律以 `docs/archive/docs/PAPER_DRAFT_v3.md`（2026-11-22）为准。已知差异：§4.1 层表缺"准入层"一行；§5 表不含 observer 通路实测（JAXPBSA 已接入 `molink/observer/`）与 HamiltonianIR；§7 题名与贡献按下方 v2 块重述。本文其余内容（T_step 成本分解、用语纪律、相关工作比较语言、写作边界）仍然有效。
>
> **v2 的题名与贡献（覆盖 §7 候选）**：
> - 题名新增候选："Admission, Integration, Composition: a Three-Layer Infrastructure for Composable Molecular Simulation"（全部 4 条候选见 `docs/archive/docs/PAPER_DRAFT_v2.md` Title 节）。
> - 贡献在原三项之上加第 4 项：*physical admission of declared compositions*（声明自洽、重复/遗漏、实现等于声明；准入-重验-退出生命周期为设计——首例 JAXPBSA 走通的是底座接入，**未过准入**，三缺口如实标注）。
> - 三层一句话：HamiltonianIR 判"物理上能不能合"，MOLINK 管"谁、何时、哪个进程、什么资源"，KERNELCRAFT 决定"step 内在 GPU 上怎么合"。

本文保存项目的研究逻辑、对外表述和论文证据路线。它与现行架构设计、模块契约配合使用；新增契约字段、Context 所有权、协议迁移和计算实验的决定仍沿用各自设计文件。本次落盘没有启动这些实现或实验。

## 1. 一句话介绍

**MOLINK 面向 GPU 分子模拟提供可复用的算法接入与执行基础设施，目标是同时降低新算法的开发成本和运行开销。当前实现以 OpenMM 为宿主。**

当前阶段的短称：**面向 OpenMM 的低开销模块化算法接入层**。

长期目标：让同一步的能量／力计算、段边界的参数／表格更新、可迟到的在线分析，共用明确的时序、数据、进程和生命周期约定，并逐步形成通用 runtime。

这里的“通用”指接入与执行机制可复用。每种算法仍需实现自身计算；每种框架仍可能需要适配器。接口覆盖范围和后端支持范围按实际实现列出。

## 2. 可直接使用的介绍

### 2.1 向同行介绍的版本

> 我们开发一个新的偏置势、修正势或分析算法，离线算出来之后，还要处理它怎么接进模拟、数据怎么放在 GPU 上、参数什么时候更新，以及怎么保证重启后行为一致。很多算法都在重复做这些工作，而且接入层的开销可能比算法计算本身还大。
>
> MOLINK 把这部分做成可复用的基础设施。目前我们先在 OpenMM 上实现统一的原生模块接口，让不同算法共用设备接入、坐标与力的转换、参数和表格更新机制，并用增强采样作为实际应用验证。后续再把段循环、worker 和资源调度等机制提炼为共用 runtime。

### 2.2 论文引言／摘要可用的英文表述

> Integrating a new algorithm into GPU molecular dynamics requires more than an energy or force implementation. Developers must also manage device execution, coordinate conventions, force accumulation, parameter updates, and state recovery. These integration tasks are often repeated across algorithms and can introduce substantial overhead when the added calculation is inexpensive. MOLINK develops a reusable module interface and execution layer for OpenMM, with explicit data and simulation semantics. Its current native GPU path shares device integration and parameter-update mechanisms across modules. Enhanced-sampling applications provide initial tests of numerical agreement, update timing, restart behavior, and runtime cost. Broader process orchestration and scheduling remain development goals.

### 2.3 对外介绍的顺序

1. 从“算法算出来以后，如何进入真实模拟”这个开发问题开始。
2. 解释接入涉及执行成本与模拟语义，且这些工作会在多个算法里重复。
3. 说明 MOLINK 共用哪些机制、算法作者负责哪些计算。
4. 给出具体模块和真实运行证据，标明硬件、精度、测量范围。
5. 最后介绍 ABI、CUDA context、IR、Kokkos 等实现，以及长期 runtime 目标。

## 3. 研究问题：算法接入的成本

### 3.1 执行成本

用下面的分解组织问题和测量：

\[
T_{\mathrm{step}} = T_{\mathrm{MD}} + T_{\mathrm{algorithm}} + T_{\mathrm{coupling}}.
\]

其中 coupling 包括数据格式转换、原子顺序映射、设备内搬运、跨设备搬运、同步、context 协调以及框架调用等成本。MD 越快、附加算法越便宜，接入成本越可能主导额外耗时。

这是成本分析框架。存在并发时，用关键路径和实测墙钟解释各项；单独测量的耗时可能重叠，不直接相加。与无 bias 基线的差值还包含算法自身计算，归因需要消融或专门测量。

历史偏置等完整作业还包含低频工作：

\[
T_{\mathrm{job}} = T_{\mathrm{setup}} + T_{\mathrm{loop}} + T_{\mathrm{shutdown}},
\]

循环墙钟包括积分、边界读数、状态更新等待、参数／表格提交，以及按配置进行的 checkpoint 工作。后台写盘与计算有重叠时，以完整墙钟衡量实际代价。

### 3.2 开发成本

接入一个新算法，通常还要重复处理：OpenMM 插件样板、内部原子序、力缓冲格式、PBC、设备执行、参数提交、错误传播和恢复状态。

MOLINK 的开发价值需要用真实新增模块展示：算法专属代码有哪些、公共机制复用了哪些、仍需编写哪些宿主适配代码。代码行数可作辅助指标，同时报告改动位置、测试负担和框架依赖。

### 3.3 论文的核心问题

> **能否提供可复用的算法模块接口，同时让接入开销接近专用原生实现，并保持模拟中的物理与状态更新语义？**

这句话导出三组需要分别提交的证据：复用与接入成本、执行成本、数值与时序正确性。

## 4. 架构分工与设计语言

### 4.1 各层职责

| 层 | 职责 | 当前边界 |
|---|---|---|
| 算法模块 | CV、bias、能量／力、插值和算法特有的数学计算 | 由模块作者实现；openmm-ES 提供其 CV／bias 模块 |
| 模块契约 | 声明数据、单位、物理含义、求值时机、资源与生命周期要求 | v0.2 文档已定义更广范围；Python 校验器仍支持 v0.1 子集 |
| OpenMM 设备接入与执行 | 装载模块、准备输入、调用模块、合并能量与力、转交参数和表格 | `MOLINKForce` 及其平台 kernel 已有实现 |
| IR／legality／planner | 表达任务与读写依赖，检查合法性，生成执行顺序 | M4 已接通单 stream 的后端内部计划；现有任务没有重排收益 |
| 通用作业 runtime | 段循环、快照、版本提交、worker、队列、背压、失败传播、联合 checkpoint | 属于后续实现范围；`molink run` 当前仍为占位 |
| 应用运行层 | 组织采样方法与具体作业，使用上述接口 | openmm-ES 当前持有自己的 runner、Sidecar 和恢复机制 |

长期三种执行形态沿用 [模块契约 v0.2](CONTRACT_v0.2.md)：`force_provider + same_step`、`periodic_update + segment_boundary`、`observer + lagged`。当前原生 Force 通路主要覆盖第一种；第二种的应用级编排由 openmm-ES 执行。

### 4.2 三类信息分开描述

| 信息 | 内容 | 何时确定 |
|---|---|---|
| 模块能力／manifest | 模块支持的数据、物理和执行约定 | 模块发布时 |
| 实例配置 | 具体原子、CV 列表、参数名、表格布局等 | 创建 Force／模块实例时 |
| 每次绑定 | 当前缓冲区指针、盒矢量与参数值 | 每次求值时 |

当前 `abi.module` 装载器按实例建立标准缓冲区和 create JSON。C++ 插件不通过解析 manifest 来证明模块的完整物理契约；静态校验、模块端检查与运行验证各自承担明确责任。实现细节见 [装载器设计](ABI_MODULE_LOADER_DESIGN.md)。

### 4.3 统一用语

| 用语 | 本项目中的具体含义 | 表述要求 |
|---|---|---|
| 低开销 | 相对明确基线测得的附加成本较小 | 给出宿主、硬件、精度、算法和计时范围 |
| 设备驻留 | 每步力通路的坐标与力保持在 GPU 上 | 仍可存在 GPU 内 gather／scatter；用“零拷贝”时列明实际消除的拷贝 |
| 物理语义明确 | 单位、原子序、坐标／PBC、力累积和求值时机有约定 | 约定、代码检查和数值验证分别说明 |
| 参数更新生效 | 提交后按规定的下一次求值或边界使用新值 | 普通执行和 Graph replay 分别验证 |
| 可恢复 | 在指定状态、精度与确定性条件下通过续跑／故障测试 | 写明状态属于 MOLINK、OpenMM 还是应用层 |
| 模块化 | 多个模块复用宿主接入与执行机制 | 列出仍需实现的算法代码和适配工作 |
| 可移植 | 某个后端在指定平台已有实现／测试 | CUDA 原生变体、Kokkos 变体和硬件覆盖分别列明 |
| 调度 | 任务依赖、执行顺序或跨步提交与资源安排 | 指明是一步内、段边界还是跨进程调度 |
| 通用 runtime | 为多种算法提供公共运行机制的长期目标 | 已实现的 Force 通路与规划中的作业运行层分别列出 |

当前 ABI 的坐标和力为 float32，能量为 float64；double Context 中的 ABI 坐标仍会转换为 float32。CPU／Reference 的 `abi.module` 实现为 GPU 宿主中转路径，依赖可用 GPU。描述精度和 CPU 支持时保留这些条件。

## 5. 当前能力与长期目标

以下为本轮阅读源码与历史结果文件得到的快照；本次文档整理没有新增运行验收。

| 内容 | 当前证据／状态 | 论文中的角色 |
|---|---|---|
| 通用 C ABI 装载、SWIG、全局参数、每粒子参数、表格、XML 序列化和宿主中转 | 有实现与专项验证 | 当前接口与执行层的主体 |
| 原子 reorder、周期坐标还原、力累积与 OpenMM context 内执行 | 有代码、数值回归和部分 nsys／性能记录 | 正确性与性能归因 |
| 后端任务 → IR → legality → 单 stream 计划 → 执行 | M4 37/37；现有任务顺序固定 | 已接通的扩展机制；尚无调度加速结果 |
| 几何 CV、静态 bias、MetaD／OPES 表格和 eABF 模块适配 | openmm-ES 有实现、对拍和部分 strict 续跑记录 | 真实应用；方法层和恢复贡献归属应用项目 |
| 新 manifest 种类、段循环、sidecar、背压和联合 checkpoint 的公共执行层 | 现有设计，MOLINK 通用实现待补 | 长期 runtime 方向 |
| 跨模块融合、多 stream 优化、OpenMM 内置 MM／PME 与模块的全局联合调度 | 属于后续研究 | 取得实现与消融数据后再形成性能主张 |
| JAX MLP、JAXPBSA 及更多计算后端 | 后续接入对象 | 用于检验更广的接口复用与运行机制 |

对应设计与实现入口：[架构设计](../MOLINK_ARCHITECTURE_DESIGN_v0.1.md)、[融合方案](MERGE_KOKKOS_PLAN.md)、[CLI](../molink/cli.py)、[校验器](../molink/manifest.py)、[M4 结果](../experiments/2026-11-02_M4_plan/RESULTS.md)。

原架构中的可重链接调度、全局执行计划和异构优化保留为长期研究目标。当前论文先围绕原生模块接入、设备执行和接口复用组织。若进一步主张调度创新，需要可重排的真实工作负载、算法与计划说明，以及相对合理手写计划的独立收益。

## 6. 当前结果如何引用

### 6.1 MOLINK 底座验证与微基准

[5090 原生 sm_120 对照记录](../experiments/2026-11-05_fulda_sm120_native/RESULTS.md)：原始运行 `20261105T230506` 的八组检查共 548 PASS、0 FAIL；这是该构建与测试矩阵的结果。

在 RTX 5090、DHFR JAC、mixed 的同次交替测量中，φ/ψ 额外开销约为 MOLINK 0.0033–0.0035 ms/步、TorchForce 0.246 ms/步，整步约从 0.388 降到 0.145 ms。引用时区分“额外开销比”与“整步加速比”，并附具体构建与 TorchForce 版本。

原生 sm_120 与 sm_75 + PTX 现场编译构建的性能在该实验中分不开。sm_89 编译完成，设备实测仍待补齐。

### 6.2 openmm-ES 应用结果

下列证据位于相邻项目，由该项目实施和记录；本轮读取了报告，未独立重跑。发布论文／独立打包时，需要明确引用和保存相应模块源码、脚本及结果版本。

- [M1 通用几何模块](../../openmm-ES/experiments/2026-11-05_molink_m1/RESULTS.md)：静态 bias 对拍、参数更新与部分续跑验证。
- [M2 表格与 eABF](../../openmm-ES/experiments/2026-11-05_molink_m2/RESULTS.md)：表格对拍、下一次求值生效、部分 strict Sidecar 崩溃续跑；独立 OPES runner 和 MOLINK 多 walker 覆盖仍有缺项。
- [MetaD 完整性能记录](../../openmm-ES/experiments/2026-11-05_metad_profile/RESULTS.md)：包括早期单次测量、被作废的批次、后台 checkpoint 以及 11-07 五轮重复。

11-07 五轮重复的条件：RTX 5090、DHFR、二维 φ/ψ WT-MetaD、101×101 表、pace 500、mixed。MOLINK／TorchForce 使用 strict + Sidecar、每 10,000 步后台 checkpoint，100,000 步运行。

| 量 | MOLINK | TorchForce | openmm-plumed（8 线程） |
|---|---|---|---|
| 循环中位数 ms/步 | 0.1573 | 0.6305 | 0.2986 |
| 循环吞吐 ns/day，2 fs | 1098 | 274 | 579 |
| 完整 `job.run` 墙钟中位数 s | 20.58 | 68.63 | 该脚本未计 setup，缺少同口径数据 |
| 完整运行吞吐中位数 ns/day | 840 | 252 | 缺少同口径数据 |

MOLINK／TorchForce 循环计时含 Sidecar、换表和后台 checkpoint；PLUMED 循环没有 checkpoint，两侧计时统计方式亦有差异，比较时保留这些配置说明。五轮范围为观测最小／最大值，尚无配对置信区间。完整运行存在循环开始前的慢样本，原因未定位；后续分段计时未复现。保留全部样本及其来源。

早期 1084 ns/day 对应 11-06 的稳态循环，排除了启动、关闭和 checkpoint。完整作业吞吐单列，使用直接测得的墙钟。上述数据支持已测简单 CV 场景，重 CV、多体系和更多平台的表现待测。

## 7. 论文主线与贡献组织

候选题名：

> **MOLINK: Low-Overhead Modular Algorithm Integration for OpenMM**

*（2026-11-17 注：此为 11-07 两层口径的候选；v2 三层叙事的候选见顶部更新块与 `docs/archive/docs/PAPER_DRAFT_v2.md`。）*

候选主张：

> MOLINK 提供一套可复用的原生 GPU 算法接入接口，在明确的数据与模拟语义下，共用宿主设备执行和参数更新机制；通过多种模块及增强采样应用，测量模块化的开发成本、正确性和运行成本。

三项贡献按证据组织：

| 贡献 | 需要展示的内容 | 已有基础与待补证据 |
|---|---|---|
| 模块边界与复用 | 新模块如何接入，哪些工作由公共层承担 | 接口、Tool S、probe、应用模块已有；需整理新增模块的接入成本和开发者示例 |
| 低开销执行 | 相同算法下，模块接口增加多少成本，各项收益来自哪里 | context 优化、微基准和简单 CV 应用已有；需原生插件对照、当前框架基线与更广负载 |
| 模拟语义与验证 | PBC、原子序、参数／表格生效、精度和状态恢复 | 有专项验证；完整应用恢复的贡献与证据归属 openmm-ES |

原生 CUDA、C ABI、插件机制和 CUDA Graph 都有既有实践。论文需要说明这一组合具体复用了什么、消除了哪些重复工作、增加多少成本，并给出可复现实验。任何“首次”或广泛优越性表述都需要另外完成相关工作审查。

### 7.1 与 openmm-ES 的文章分工

MOLINK 的中心问题：算法模块如何高效、可复用地进入模拟引擎。

openmm-ES 的中心问题：CV／bias 执行、历史状态更新、提交时序与可恢复增强采样工作流如何协作。

共享实验可作为跨项目应用证据，写明模块、执行底座与方法运行层的贡献。openmm-ES 的 Sidecar、采样方法、故障恢复和后台 checkpoint 结果需按所属实现叙述。

## 8. 主图与最小证据路线

| 主图 | 回答的问题 | 最小内容 |
|---|---|---|
| 1：架构与新增模块实例 | 作者具体写什么，公共层承担什么 | 模块／契约／宿主／应用层示意；两个模块的配置与接入代码 |
| 2：开销分解与消融 | 加速来自何处，模块化付出多少成本 | 相同算法的原生最小插件、MOLINK、框架路径；context、同步、搬运和转换的分项证据 |
| 3：模块与负载矩阵 | 接口能否复用，收益如何变化 | 便宜计算与较重计算、体系规模、参数／表格大小和更新频率；目标卡上重复与误差条 |
| 4：真实模拟 | 接入后是否正确且实用 | 数值对拍、更新生效、适用的续跑测试；循环与完整作业墙钟分列 |

工作优先级建议：

1. 整理可复现的底座版本、模块源码、构建参数与已有证据。
2. 选两个计算特征不同的模块，形成完整接入示例并记录开发工作量。
3. 加入同算法的最小专用 OpenMM 原生插件对照，测量公共模块接口自身的成本。
4. 保留现有版本化 TorchForce 基线，并补当前推荐接口、适用的 OpenMM 原生 Force 与应用基线。
5. 补复杂 CV／较重模块、多体系或规模变化，检查收益与退化边界。
6. 若论文标题进一步强调通用 runtime／调度，完成对应运行机制及其独立验证后扩展主张。

这里保存研究建议和证据要求，不设新的性能门槛，也不启动 GPU 作业。已有测试数量作为回归证据；科学应用、采样质量和自由能结果按各自问题另行评价。

## 9. 相关工作与比较语言

以下链接沿用 2026-11-06 讨论时核查的官方来源；正式写稿时重新固定版本与引用。

| 相关工作 | 已提供的能力 | MOLINK 应具体比较的方面 |
|---|---|---|
| [OpenMM CustomCPPForceImpl](https://docs.openmm.org/latest/developerguide/09_customcppforceimpl.html) | 简化外部计算库的跨平台 C++ Force 接入 | 原生 GPU 通路、数据转换、接入代码与执行成本 |
| [openmm-torch](https://github.com/openmm/openmm-torch) | PyTorch 模型接入；上游推荐 PythonTorchForce，支持 GPU 内坐标／力交换 | 固定版本、接口、Graph 配置及相同算法后比较；旧 TorchForce 结果保留其版本边界 |
| [MDI](https://molssi.org/software/mdi-2/) | 以标准 driver／engine 命令组织化学程序间协作 | 接口粒度、进程模型、设备执行与使用场景 |
| openmm-plumed | 真实增强采样应用基线 | 相同方法参数、CPU 线程、更新频率、输出与 checkpoint 配置；模块计时与完整作业分开 |

对“直接写 CUDA 插件也可以很快”的比较，以实验和接入示例回答：公共接入代码复用了多少，模块作者还需写什么，相对专用插件增加多少成本，哪些负载能摊薄这部分成本。

## 10. 写作时保留的边界

- 当前已测低开销路径以 OpenMM／CUDA 为主；跨引擎、跨框架和多平台能力随实现与测试扩展。
- 设备驻留路径中仍有 GPU 内数据整理。每步 CPU／GPU 传输、设备内拷贝与启动／边界传输分别统计。
- same-step 力计算、段边界更新和迟到观察具有不同时间语义；描述调度时写明所在层次。
- Graph 捕获可能固化按值传入的 kernel 参数。后续 Graph 工作需验证参数／表格更新、失效／重建及恢复后的执行语义。
- 性能倍率附具体算法、体系、GPU、精度、基线版本和计时范围。额外开销、循环吞吐和完整作业吞吐各自报告。
- 已有简单 CV 结果作为初始应用证据。更重算法、MLP、QM 修正项与在线分析的收益通过相应负载验证。
- 论文叙述从问题、设计选择和证据展开；ABI、Kokkos、CUDA、IR 等实现细节服务于具体设计解释。

## 11. 后续文件如何使用本文

对外介绍采用 §1–2；引言与研究问题采用 §3；架构图与术语采用 §4；当前能力和结果采用 §5–6；论文贡献、主图和实验规划采用 §7–9。

实现细节以 [架构设计](../MOLINK_ARCHITECTURE_DESIGN_v0.1.md)、[契约 v0.2](CONTRACT_v0.2.md)、[融合方案](MERGE_KOKKOS_PLAN.md) 和 [装载器设计](ABI_MODULE_LOADER_DESIGN.md) 为入口。历史结果按各报告的日期、条件和后续追加记录解释；更新叙事时保留原始证据出处。
