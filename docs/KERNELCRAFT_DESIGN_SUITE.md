# KERNELCRAFT 设计文档套件(索引)

> **2026-12-07 状态（整理文档时补）**：V1（V1-0…V1-7）也已全部完成，证据 `experiments/2026-11-1{4,5}_kernelcraft_v1_*/`；下面"V0 之外（V1–V4）仍是设计"中 V1 部分已过时。

> **状态:V0 已实现(批次 0–6,2026-11-12/13)**,代码 `compiler/kernelcraft/`,验收
> `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。V0 之外(V1–V4)仍是设计与计划;
> 性能数字只有 `experiments/2026-11-13_kernelcraft_v0_batch6/` 的 V0 基线实测,不是加速声明。
>
> **来源与决定(2026-11-12,用户)**:RFC 原独立成文,用户确认
> "KERNELCRAFT 归入 MOLINK 生态"——设计文档迁入本仓库,词汇向 MOLINK 对齐,
> 不另造平行术语。KERNELCRAFT 设计稿(RFC)全文:`../KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md`(下称"RFC")。

## 1. KERNELCRAFT 是什么

**Physics-Constrained GPU Execution Graph Compiler for Molecular Dynamics**
——分子动力学专用 GPU 执行图编译器。输入已定义好的物理任务与算子能力声明,
输出单个 MD step 的设备端执行计划:kernel 组合、buffer 布局、stream/graph
拓扑、边界同步、运行时分支、性能/正确性报告(RFC §0.1)。

五条核心约束(RFC §0.1,全文有效):不改物理模型与状态更新顺序;不以未披露
的数值近似换性能;**opaque kernel 也是合法编译单元**;不宣称所有 workload
都更快(必须证明何时不值得编译);保留逐层 fallback。

## 2. 在 MOLINK 中的位置

**用户决定(2026-11-13)**:"他俩直接合并到一个项目了  就没有主从了 就是
其中一部分模块了"。→ KERNELCRAFT 是 MOLINK 的一个模块,两者之间没有主从关系。

下图只表示**分工**(KERNELCRAFT 管 step 内部在设备上怎么跑,MOLINK 其余部分
管 step 之间与模块之间),不表示主从:

```text
HamiltonianIR(算什么/是否物理等价)
      │  physical contract
      ▼
MOLINK 模块级部分(谁何时跑、算法怎么接入、跨模块 overlap)
      │  module manifest + Scheduling IR + 全局 DAG(ARCH §6)
      ▼
KERNELCRAFT 模块(step 内部:一个编译单元在 GPU 上怎么跑)
      │  L1–L4 step IR(RFC §1)
      ▼
设备执行(CUDA kernels / CUDA Graphs / cuFFT)
```

- **MOLINK 模块级部分管 step 之间与模块之间**:module manifest、全局 DAG、
  合法性、overlap、进程/背压/checkpoint(ARCH §0.2)。
- **KERNELCRAFT 模块管 step 之内、设备之上**:把一个编译单元(某个 Compilable
  模块的算子群,乃至整个 step 的 force/integrate 管线)编译成局部执行计划。
- **接口要求**:KERNELCRAFT 的计划必须能以 MOLINK Scheduling IR
  (Task/Edge/Buffer,ARCH §6.2)无损表达(06 §4),同一项目内两部分共用这套表示。

> **已作废(用户 2026-11-13,见本节开头原话)**:原 §2 标题"与 MOLINK 的分层关系
> (主从裁决)"及以下表述——"最终调度权在 MOLINK 链接器(ARCH §4.1:'模块带调度,
> 但不带最终调度权')";"KERNELCRAFT 的输出是提案,不是命令……交给 MOLINK 链接器
> 采纳、修改或拒绝;自身永不持有跨模块最终调度权"。
- 生态入口一致:spilopelia、JAXPBSA、SEXTANT/MLP 等按 MOLINK 契约接入
  (observer / force_provider / periodic_update);KERNELCRAFT 只对其中
  声明了内核级细节的 Schedulable/Compilable 模块做 step 内编译,
  Opaque 模块对它同样是黑盒(RFC §1.2,与 ARCH §4.3 同构)。

## 3. 词汇映射表(对齐纪律:一律用左列 MOLINK 词)

| KERNELCRAFT RFC 用语 | MOLINK 对应(已实现/已定义) | 裁决 |
|---|---|---|
| L0 Capability Contract、OperatorDescriptor | Module Contract v0.2 字段:`kind`/`timing`/`io`/`buffers`/`stages`/`variants`/`scheduling`/`side_effects` | **不造第二套 manifest**。算子级描述只作为 Schedulable/Compilable 模块 `stages`/`side_effects` 的细化(schema 升版本表达),不另立平行文件 |
| L1 状态版本 `pos@t`/`state_version` | Scheduling IR Edge.`state_epoch`、Task.`state_version`(ARCH §6.2) | 统一用 **epoch/version** 术语 |
| L2 算子依赖图 RAW/WAR/WAW | Edge.`type: RAW\|WAR\|WAW\|EVENT\|PHYSICAL\|COLLECTIVE`(ARCH §6.2) | 直接沿用,含 `PHYSICAL` 依赖(积分同步力、约束次序、RNG 时机) |
| L3 Kernel & Schedule IR、fusion groups | Heterogeneous Linker 输出:Task.`device_variants`、`launch_constraints` | L3 是链接器的设备端细化,KERNELCRAFT V1 起作为其编译服务 |
| L4 Executable Plan | Micro Runtime 执行的 DAG + MOLINKForce 插件 | L4 产物喂给 Micro Runtime |
| Verifier 规则书 | Legality pass(ARCH §6.3 第 1 步) | 同一概念;本文档套件 02 给出 step 内规则明细,反哺 Legality pass |
| Cost Model | Task.`cost_model`、`profiling_id` | 共用测量点定义 |
| CUDA Graph Executor | Task.`is_capturable`;bench 变体 B | 共用 |
| Plugin Capability Contract(RFC V3) | 契约三类模块 Opaque/Schedulable/Compilable(ARCH §4.3)+ Contract v0.3 草案 | RFC V3 设计并入 MOLINK 契约演进,不再独立成文 |
| JIT artifact cache / cache key | DKMS 式缓存键(ARCH §9.3) | 对齐键组成(架构、toolkit、IR/pass 版本、精度策略) |

## 4. 遗留冲突清单(2026-11-12 **已裁决**;记录:`ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md`)

1. **代码落点**:已定 `compiler/kernelcraft/`(用户选)。
2. **V0 实现语言**:已定 Python 分析层 + CUDA C++ 执行器(用户选;偏离
   RFC §12.1,ADR 已记,RFC §12.1 已加注)。
3. **命名**:仓库内文档命名沿 MOLINK 全大写惯例(`KERNELCRAFT_*_V0.md`);
   RFC 文件名已改为 `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` 对齐。

## 5. 文档清单与阅读顺序

| 编号 | 文档 | 内容 |
|---|---|---|
| 00 | [../KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md](../KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md) | KERNELCRAFT 设计稿(RFC):总体设计、V0–V4 版本、算法、验证与论文设计、prior-art(PART IX 外部链接齐全) |
| 01 | [KERNELCRAFT_ARCHITECTURE_V0.md](KERNELCRAFT_ARCHITECTURE_V0.md) | 五层 IR 与 V0 落地范围、pipeline 取舍、执行模型、模块划分、技术选型 |
| 02 | [KERNELCRAFT_SEMANTICS_V0.md](KERNELCRAFT_SEMANTICS_V0.md) | 状态 epoch、算子效应模型(对齐契约字段)、Verifier 规则书 R-01…(§4.1 逐条实施细则)、数值语义 |
| 03 | [KERNELCRAFT_CONSTRUCTION_PLAN_V0.md](KERNELCRAFT_CONSTRUCTION_PLAN_V0.md) | 锁定决策、环境前提(阻塞项)、批次拆分(含文件清单)、Work Package、Gate、风险 |
| 04 | [KERNELCRAFT_VERIFICATION_BENCHMARKS_V0.md](KERNELCRAFT_VERIFICATION_BENCHMARKS_V0.md) | 四条证据链 V0 落地、oracle 协议、容差策略、缺陷注入(NT-01…NT-09)、V0 workload、与 MOLINK bench 的关系 |
| 05 | [KERNELCRAFT_STEP_SPEC_V0.md](KERNELCRAFT_STEP_SPEC_V0.md) | step spec v0:schema、字段表、内建算子清单(钉死数学形式)、校验与诊断码、spec 层负向用例、SS 决定(2026-11-12 细化新增) |
| 06 | [KERNELCRAFT_IR_MODEL_V0.md](KERNELCRAFT_IR_MODEL_V0.md) | IR 数据结构、pass 规范(elaboration/epoch SSA/效应/DAG/liveness)、dump 与 trace 格式、Task/Edge/Buffer 映射、不变量 I1–I8(2026-11-12 细化新增) |

先读 RFC(全貌),再 01→02→05→06→03→04(可开工粒度)。V1+ 的版本规划、
fusion 算法细节、论文设计**不另立文档**,以 RFC 对应章节为准;与 MOLINK
契约演进相关的部分(如 RFC V3 Plugin Capability Contract)并入契约文档线
(CONTRACT_v0.3 草案)。

## 6. 决策变更纪律

本套件中"锁定决策(D-x)"被推翻,或 §4 冲突清单出结果,须在本仓库
`docs/` 补 ADR 说明理由(沿本仓库 ADR-002 惯例),并同步回改本套件与 RFC
受影响章节。RFC 中与本文档冲突处,以本套件(更新、更细)为准;RFC 未覆盖处
以 RFC 为准。
