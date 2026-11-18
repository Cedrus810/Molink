# KERNELCRAFT 架构(V0)

> 上游:RFC(`../KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md`,章节号
> `RFC §n`)+ 套件索引([KERNELCRAFT_DESIGN_SUITE.md](KERNELCRAFT_DESIGN_SUITE.md),
> 词汇一律对齐 MOLINK)。本文把 RFC PART II/PART V 落到 **V0 可开工粒度**。
>
> 状态:已实现(批次 0–6,2026-11-12/13);验收见 `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。

## 0. 定位与边界

- **输入**:已定义好的物理任务(Hamiltonian、状态变量、积分器、观测)+ 算子
  能力声明。V0 阶段以**手工对齐的 typed step spec**(JSON/YAML)进入;
  从 MOLINK module manifest 自动导出属后续版本,不阻塞 V0。
- **输出**:单个 MD step 的设备端执行计划 + 可执行 trace。
- **在 MOLINK 中的位置**(套件索引 §2):KERNELCRAFT 是 MOLINK 的一个模块,
  无主从(用户 2026-11-13)。V0 自带最小执行循环执行自己的计划(见 §3),
  接入 MOLINK Scheduling IR 是 V1+ 的事,但 V0 的 IR 节点必须**可无损映射**到
  Task/Edge/Buffer(ARCH §6.2)。
- **非目标**(RFC §0.1):重定义势能、替换 HamiltonianIR、复刻完整
  OpenMM/GROMACS、仅仅包装 CUDA Graphs。

## 1. 五层 IR 与 V0 落地范围

| 层 | 名称 | 核心对象 | V0 落地范围 |
|---|---|---|---|
| L0 | Physical/Capability Contract | Hamiltonian hash、operator、units、precision、side effects | **最小实现**:step spec 内联 contract 块(单位、精度、算子清单);能力声明字段名对齐契约 v0.2(`kind/timing/io/buffers/stages/side_effects` 的 step 内细化) |
| L1 | MD Step IR | state epochs、force evaluation、integration stage、observable | **V0 主体**:完整状态 epoch 标签与积分阶段(见 02 §2) |
| L2 | Operator/Dataflow IR | typed buffers、gather/scatter、reduce、atomic、memory effects | **V0 主体**:完整效应标注(02 §3);Edge 类型沿用 `RAW/WAR/WAW/EVENT/PHYSICAL/COLLECTIVE`(V0 只产生前三种 + PHYSICAL) |
| L3 | Kernel & Schedule IR | fusion groups、launch geometry、arena、streams、graph variants | **退化实现**:仅拓扑执行序 + 单 stream + launch geometry;**无 fusion、无 graph variants**(V1 起) |
| L4 | Executable Plan | cubin、graph exec、persistent memory、tuning record、fallback | **退化实现**:plan = 固定 unfused 执行序,预编译 cubin 绑定 + 依赖序 launch + trace;无 tuning、无 fallback 分支(V0 没有变换可回退) |

设计含义:V0 的"编译器"输出本质上是一份**被验证过的调度说明**——证明
"不 fusion 也能正确跑"。这是 RFC 对 V0 的定位:可信赖的实验支架,不是快的
MD 引擎(RFC PART I V0 末尾)。

## 2. 编译 Pipeline:全量 pass 序列与 V0 取舍

全量序列照录 RFC §2;标注 V0 取舍:

```text
Parse/Import                        [V0 ✓ step spec JSON/YAML]
  -> Contract validation            [V0 ✓ L0 内联 contract 校验]
  -> Shape/Unit/Precision inference [V0 ✓ 单位/精度静态检查(02 §5)]
  -> State SSA / Epoch assignment   [V0 ✓ 核心 pass(02 §2)]
  -> Effect & Alias analysis        [V0 ✓ 核心 pass(02 §3)]
  -> Physical legality verification [V0 ✓ Verifier 规则书(02 §4)]
  -> Dependence DAG construction    [V0 ✓ RAW/WAR/WAW + PHYSICAL + 拓扑序]
  -> Canonicalization / CSE         [V0 ✗(V1)]
  -> Fusion candidate generation    [V0 ✗(V1,RFC §3)]
  -> Memory lifetime and placement  [V0 部分:liveness 分析用于 trace 与
                                      越界诊断;arena 分配 V1(02 §6)]
  -> Schedule & Graph partition     [V0 ✗(V1)]
  -> Hardware cost model            [V0 ✗(V1)]
  -> Candidate codegen / binding    [V0 ✗ 源码生成;只绑定预编译 kernel]
  -> Numerical test gate            [V0 ✓ 形态是"离线验证 suite"(04 §2),
                                      不是编译期 gate]
  -> Profile / autotune             [V0 ✗(V1,RFC §6)]
  -> Plan selection + cache         [V0 ✗(单一计划)]
  -> Executable graph + fallback    [V0 ✓ 退化形态:固定计划;无 fallback]
```

原则(承 RFC §2):静态检查与运行时守卫互补。V0 无邻居表(直接 O(N²) pair
或给定拓扑 pair,02 §1),故无 neighbor epoch 运行时守卫;该项属 V2,
设计预留见 MOLINK `docs/NEIGHBOR_LIST_DESIGN.md`(邻居表工作已在 MOLINK
侧展开,V2 直接复用其结论)。

## 3. V0 执行模型

- 单 GPU、固定粒子数、预先给定拓扑;无 PME、无约束、无压力耦合(RFC PART I V0)。
- **不使用 CUDA Graphs**:Executor 按 DAG 拓扑序逐个发射预编译 kernel
  (普通 `cudaLaunchKernel`)。CUDA Graph 是 RFC V1 能力;V0 的价值恰在
  提供"无 graph、无 fusion"基线(= MOLINK bench 里 variant B 的对照组,
  见 04 §6)。
- 单 stream;依赖为空的算子**不用**多 stream 并行——保持执行序确定性,
  trace 可逐条复核。
- 每 step 一个显式同步边界;观测输出批量拷回(不逐步 host sync)。
- 积分器:Velocity Verlet,分期公式照 RFC §7.1;`F(t)` 复用前必须通过
  epoch 有效性检查(R-06,02 §4)——V0 无 lambda 更新,该检查仍必须实现。

## 4. 在 MOLINK 七层栈中的位置(ARCH §4.2)

| MOLINK 层 | KERNELCRAFT 对应 |
|---|---|
| Module Packaging | 不涉及(V0 无模块打包;step spec 是静态输入) |
| Compute IR | L1+L2 的物理语义部分(能量/力/更新时序) |
| Scheduling IR | L2 依赖图 + L3 退化执行序;**节点结构必须可映射 Task/Edge/Buffer** |
| Heterogeneous Linker | V1+ 的宿主;V0 只自查自己的计划 |
| Codegen/AOT | V0 只绑定预编译 kernel;NVRTC/nvJitLink V1 |
| Micro Runtime | V0 自带最小执行循环(§3),V1+ 归 MOLINK Micro Runtime |
| OpenMM Adapter | V0 无;OpenMM 仅作外部 oracle(04 §2) |

## 5. 工程模块划分(V0 子集;落点见冲突清单 1)

全量树见 RFC §12;V0 只建以下子集,其余目录到对应版本再建:

```text
kernelcraft/                   # 落点 compiler/kernelcraft/(已定,ADR O-1)
  api/                         # typed step spec、算子注册表、IR 节点、诊断码(05)
  frontends/                   # step spec parser(含 L0 contract 块;05)
  ir/                          # Step IR / Operator IR 节点定义(06 §1)
  analysis/                    # elaborate、epoch SSA、effect/alias、legality、DAG、liveness(06 §2)
  backends/cuda/               # kernel 绑定表、launch 发射器(无 graphs/)
  operators/                   # force zero、谐键、截断 LJ、VV 分段、CV(批次内;数学形式钉死于 05 §3)
  runtime/                     # 执行循环、同步边界、trace 采集(06 §2.7/§3.3)
  verification/                # CPU fp64 oracle、数值对照 harness
  tests/ir|frontend|verifier|kernels|md/   # IR/前端/Verifier(无 GPU)/ kernel / 轨迹(需 GPU)
  tools/                       # DOT/JSON dump、trace 打印
```

## 6. 技术选型(锁定决策,推翻须 ADR)

| # | 决策 | 出处/理由 |
|---|---|---|
| A-1 | 构建产物只落 `build/`,**零安装、不动 `openmm_dev`**(本仓 CLAUDE.md 环境表);任何环境操作须用户当次允许 | 全局规矩三;molink CLAUDE.md |
| A-2 | OpenMM 8.6.1 钉版本,仅作外部 reference oracle(RFC §11 路径 A);路径 B/C 不在 V0 | RFC §11、PART IX #8 |
| A-3 | V0 kernel 全部**离线预编译**,不引入 NVRTC | RFC PART I V0、§12.1 |
| A-4 | V0 不使用 CUDA Graphs(§3) | RFC V0 范围 |
| A-5 | Python 不进每-step 关键路径 | RFC §12.1 |
| A-6 | 不建 LLVM/MLIR/Triton 多套同义实现(与 molink ADR-002 同方向) | RFC §12.1;molink compiler/ 占位说明 |
| A-7 | `CUDA_ARCHITECTURES` 可配置;构建/缓存键含架构、toolkit、编译器、IR/pass 版本、精度策略(对齐 ARCH §9.3) | RFC §12.1 |
| A-8 | V0 的 IR/分析/Verifier 实现语言:**已定 Python**,执行器 CUDA C++(用户 2026-11-12,`docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md` O-2) | 冲突清单 2 |

## 7. 与后续版本的接口预留

V0 数据结构为 V1+ 预留(只留字段形状,不实现):

- 算子描述中 `inlineable/capturable/deterministic_level`(RFC §1.2)——
  V0 填常量,不消费;`is_capturable` 命名对齐 Task 字段。
- buffer 抽象保留 `device/owner/alias_policy/memory_space`(RFC §4.3 +
  ARCH §6.2 Buffer);V0 单 device、无 alias 复用。
- L2 节点携带 `profiling_id` 与 `cost_model` 挂点(ARCH §6.2 Task),V0 空置。
- step spec schema 版本号从 v0 起,破坏性变更 bump 并记录。
- epoch/版本号沿 openmm-ES 原则:单调递增版本号 + `run_id`/`seq` 身份,
  **不用 hash 做身份**(契约 v0.2 §2)。
