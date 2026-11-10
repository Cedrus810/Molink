# OpenMM Hybrid Execution Backend：Kokkos + Native CUDA/HIP

> **项目状态**：技术设计 / 实施计划（尚未实现）  
> **版本**：v0.1 · 2026-10-26  
> **基线**：OpenMM 8.6.1；Kokkos 版本在 P0 阶段选定并锁定  
> **项目代号（暂定）**：OpenMM-Hybrid / HybridMD  
> **核心原则**：Kokkos 管可移植算子；原生 CUDA/HIP 保留高性能专用路径；统一调度与数据驻留，先正确再加速。

---

## 0. Executive Summary

本项目不以“把 OpenMM 所有 kernel 翻译成 `Kokkos::parallel_for`”为目标，而是探索一种**混合执行后端**：

1. 在同一个 OpenMM `Context` 的生命周期内，让 **Kokkos 编写的通用计算算子**与 **OpenMM 原生 CUDA/HIP 算子**协作；
2. 优先保持粒子坐标、速度、力、邻居表和 PME 工作区的**设备端驻留**，避免每个 MD step 的跨设备搬运；
3. 让任务调度能够选择 Kokkos、原生 GPU kernel、必要时的 CPU kernel，并显式管理依赖、stream/event 与同步；
4. 在真实模拟基准上验证收益，只有有证据的优化才进入主路径。

**首要技术风险**：OpenMM CUDA 平台目前通过 CUDA Driver API 的 `cuCtxCreate` 创建并管理 `CUcontext`。不能仅因为 Kokkos 支持 CUDA，就假设二者自动共享 context、stream、allocator、数组以及运行时生命周期。**这个兼容性必须优先实验验证**。

**推荐开发策略**：先以 **OpenMM 原生 Platform 上的新增 Force/Kernel 插件（旁路原型）**验证互操作，再视结果进行 **OpenMM fork 中的细粒度调度/融合改造**。一开始**不**重建完整 `KokkosPlatform`。

### 非目标（第一版）

- 不替换 OpenMM 现有 PME、FFT、约束求解器与成熟 nonbonded 内核。
- 不保证“CPU 计算 bonded + GPU 计算 nonbonded”必然比纯 GPU 快；它是要验证的实验假设。
- 不承诺所有 OpenMM `Force` / `Integrator` / 设备都立即可用。
- 不重新实现 OpenMM 用户态 Python API、轨迹格式或力场生态。
- 不把不同步的 CPU/GPU 工作直接当成有意义的 overlap：MD step 的 force 合并与积分仍有显式依赖。

---

## 1. 现状与切入点

### 1.1 OpenMM 现有基础

截至本计划撰写时，OpenMM 8.6.1 是已发布版本。公开文档列出的执行平台包括 `Reference`、`CPU`、`CUDA`、`HIP` 和 `OpenCL`，没有官方 `KokkosPlatform`。

OpenMM 关键接口包括：

- 高层：`System`、`Context`、`Integrator`、`Force`、`ForceImpl`；
- 平台级：`Platform`、`KernelFactory`、`KernelImpl`；
- GPU 公共设施：`ComputeContext`、`ComputeArray`、`ArrayInterface`、`NonbondedUtilities`；
- CUDA 专用：`CudaContext`、`CudaArray`、CUDA stream、CUDA FFT 等。

**注意**：`KernelImpl` 不等于一个 GPU launch；一个实现可以发射多个 kernel，也可能多个实现共享一个 GPU kernel。OpenMM 的 Common Compute 已经复用多平台代码。项目需要证明 Kokkos 额外带来的价值，而不是重复已有抽象。

### 1.2 目标定位

| 计算模块 | 首选执行路径 | 第一版计划 | 原因 |
|---|---|---|---|
| Bond / Angle / Torsion | 现有 CUDA/HIP 或 Kokkos GPU | 作为首个实验模块 | 逻辑规整，便于验证互操作；但 OpenMM 原生 bonded 已较成熟，不能预设提速 |
| 自定义局域势 / restraints | Kokkos GPU | 首选实际应用 | 可控、适合尝试 fusion 和跨架构复用 |
| Reduction / 辅助小算子 | Kokkos 或原生 GPU | 按 profiling 选择 | 对同步/launch 开销敏感 |
| Nonbonded short-range | 原生 CUDA/HIP | 保留 | 热点复杂，需延后做对照 |
| PME / FFT | 原生 CUDA/HIP + vendor 库 | 保留 | 避免不必要的性能回退和数值偏差 |
| Neighbor list / atom reorder | OpenMM 原生实现 | 保留，接入正确性协议 | 与设备布局、索引映射深度耦合 |
| Constraints / integrator | OpenMM 原生实现 | 保留 | 影响稳定性与重现性 |
| CPU bonded | Kokkos OpenMP / Serial | 只作为可切换实验路径 | 坐标/力搬运常常抵消计算收益 |

### 1.3 核心研究假设

- **H1（互操作）**：能在 OpenMM 的 GPU context 内安全调用 Kokkos 计算并直接访问受 OpenMM 管理的设备缓冲区。
- **H2（融合）**：选定场景中，一批小算子的 launch/访存/同步开销能被 fusion 或调度改进有效降低。
- **H3（可移植）**：同一个 Kokkos 算子主体能够运行在 CUDA 与 HIP 上，且性能开销在可接受范围内。
- **H4（异构）**：只有满足低传输成本、有效 overlap 或特殊硬件约束的任务，才值得放到 CPU；纯 GPU 默认仍是对照组与回退路径。

每个假设都有单独的测量与否决门槛，不互相捆绑。

---

## 2. 建议架构

```text
                    OpenMM System / Context / Integrator
                                  |
                             ForceImpl API
                                  |
                         HybridKernelAdapter
                                  |
             +--------------------+--------------------+
             |                    |                    |
       Kokkos Operators     Native GPU Operators     CPU Experiments
       (CUDA / HIP)         (CUDA / HIP / FFT)        (OpenMP / Serial)
             |                    |                    |
             +--------------------+--------------------+
                                  |
                    Execution Planner / Dispatcher
                    dependency DAG + stream/events
                                  |
                         Buffer / State Adapter
                  coordinates / forces / energy / box
                                  |
                    Existing OpenMM GPU Context
                  (lifetime, device, stream, arrays)
```

### 2.1 `HybridKernelAdapter`

负责将已选择的 OpenMM kernel 调用转换为统一执行请求，而不是独立创建第二套完全不相关的 MD 状态：

- 记录计算功能（能量、力、参数导数、virial 等）；
- 声明读取和写入哪些 buffer；
- 声明所需 precision、periodic box、索引映射与原子重排序依赖；
- 根据配置路由到 Kokkos 或原生 kernel；
- 保证与原有 `ForceImpl`、force group 和状态更新语义兼容。

**落地顺序**：第一版只接入一个独立 `Force`；之后再决定是否有必要替换现有内建 bonded 调度。

### 2.2 `BufferAdapter`：零复制优先

关键不是“多写一种 `View`”，而是**遵守 OpenMM 内存所有权**：

- OpenMM 原始位置/速度/力 buffer 仍由对应 `Context` 管理；
- Kokkos 借用现有指针，使用 **unmanaged view** 描述数据；
- 不由 Kokkos 释放 OpenMM 分配的内存；
- 禁止默默产生每步 host mirror / `deep_copy`；
- buffer 若发生扩容、重排序或 context 重建，已有 view 必须失效并重新绑定。

必须专门处理：

1. OpenMM 的设备内部原子排列与用户原子索引可能不同；
2. `single`、`mixed`、`double` 的坐标/补偿坐标格式不同；
3. CUDA/HIP 平台的力累积使用固定点整型缓冲机制，不能直接假定 `float3` 加法就是兼容的 force accumulation；
4. 参数更新、周期边界、box 向量更新及 context 重新初始化会使缓存数据失效；
5. kernel 必须严格处理 padding atoms、数据对齐及单位制。

**禁止的捷径**：每个 timestep 调 `getState(getPositions=True)` 把数据下载到 CPU，再拷回 GPU；这既不是零复制，也会改变时序开销。

### 2.3 `ExecutionPlanner`：先显式依赖，再考虑 DAG

第一版单 stream 的顺序执行即可：

```text
update box / atom order
  -> prepare shared buffers
  -> evaluate selected bonded / custom operators
  -> native nonbonded + PME
  -> merge force + energy
  -> constraints / integrate
```

第二版才尝试多 stream + 事件依赖，所有写冲突必须明确标注。由于 bonded 和 nonbonded 在同一时间步通常都读取相同坐标、最终都对力有贡献，多 stream 不代表它们能够在积分前免同步。

建议将任务描述为：

```text
Task {
  backend: NativeCUDA | NativeHIP | KokkosCUDA | KokkosHIP | KokkosCPU
  reads:    [buffer + version]
  writes:   [buffer + write_mode]
  depends:  [task_id]
  stream:   optional
  sync:     none | event | host_barrier
}
```

这些只是设计层伪接口，**不是**声称 OpenMM 已提供对应类型。

### 2.4 混合 CPU/GPU 的前提

CPU bonded 不是默认优化，而是可选实验：

- 纯 GPU 仍保留为 **baseline**；
- 只在坐标已可复用地驻留在 host、计算可重叠、或设备严重闲置时尝试 CPU 任务；
- 显式记录 H2D / D2H、PCIe、pinning、CPU 线程以及最终合力同步成本；
- 同一个 MD step 中，`position -> force -> integration` 的依赖不能被“异步”宣传掩盖；
- 对典型 1～10 万原子常规 MD，**预期纯 GPU 很可能更好**，必须让数据决定是否启用异构分配。

### 2.5 Native backends 作为一等公民

Kokkos 不接管 FFT/PME。架构应允许 Kokkos 与手工优化 CUDA/HIP kernel 混用，对高度专用的 kernel 保留 escape hatch。跨设备可移植性与极限性能是两个不同维度。

---

## 3. 第一优先级风险：CUDA Context / Stream 互操作

OpenMM CUDA 当前源码通过 `cuCtxCreate` 建立独立 `CUcontext`，并通过 `CudaContext::getCurrentStream()` 返回当前 stream。Kokkos 则允许使用外部 CUDA/HIP stream 构造执行空间，但这**不自动保证**与 OpenMM 自己创建的 context、设备内存和 CUDA runtime 状态兼容。

### P0 必做实验（Go / No-Go）

- [ ] 在同一个 GPU 上分别独立创建 OpenMM CUDA `Context` 与 Kokkos 执行环境，记录 CUDA Driver/Runtime 版本与活跃 context。
- [ ] 验证当前线程中 OpenMM `CUcontext` 是否被 Kokkos runtime 正确使用，而非偷偷切入另一 primary context。
- [ ] 验证 OpenMM stream 与 Kokkos 外部 stream 的兼容性、顺序与完成语义（不要仅凭类型强转推断）。
- [ ] 在 *OpenMM 创建的 GPU 缓冲区* 上运行 Kokkos read/write microkernel，确认没有非法地址访问、隐式复制或数据竞争。
- [ ] 验证 Kokkos 初始化/结束、OpenMM context 销毁、重复创建、异常恢复、多 GPU 与多线程情况下的资源生命周期。
- [ ] 使用 CUDA profiler / memory allocation trace 确认真正的共享内存与同设备执行。

### Go / No-Go 判据

- **GO**：可在单 GPU、单 OpenMM context 内安全共享 buffer，且顺序与生命周期可靠。
- **CONDITIONAL**：可共享，但需要受控的 context/stream 适配层、源码小补丁或受限制配置；接受明确维护成本后继续。
- **NO-GO**：必须每 step 反复搬运状态、无法稳定共享 context，或需要危险的未定义生命周期；**停止完整后端计划**，转为独立 Kokkos 力场/算子库，不硬造 `KokkosPlatform`。

这是一条真正可能改变项目路线的技术门槛。

---

## 4. 分阶段施工路线

### P0 — Baseline 与互操作验证

**目标**：判定 OpenMM + Kokkos 是否能够零复制、正确地共存。

任务：

- [ ] 锁定 OpenMM 8.6.1 源码提交、Kokkos 稳定版本、CUDA toolkit 与编译器版本；保留 build manifest。
- [ ] 建立未经修改的 CUDA 平台性能与正确性基准。
- [ ] 画出 CUDA/HIP `Context`、数组、stream、force buffer、reorder 的真实生命周期图。
- [ ] 做最小 Kokkos read/write kernel，测量同 stream 和独立 stream 的行为。
- [ ] 量化单 launch、`fence`、event、host transfer 成本。

**交付**：`docs/P0_interop_report.md`、最小复现、sanitizer / profiler 记录。  
**完成标准**：明确 GO / CONDITIONAL / NO-GO，不以“可以编译”为验收结果。

### P1 — 最小功能原型：插件优先

**目标**：在现有 CUDA Platform 下让新加的 `Force` 通过 Kokkos 计算，其他 Force、PME、积分器仍由 OpenMM 处理。

任务：

- [ ] 建立 `KokkosForce`、`KokkosForceImpl`、`CalcKokkosForceKernel` 和 `KernelFactory` 原型。
- [ ] 开发一个简洁的 harmonic-bond 或 positional-restraint kernel。
- [ ] 使用 OpenMM 管理的坐标与输出 buffer；遵循正确的固定点力累积协议或兼容的 staging/merge 路线。
- [ ] 完成 CPU reference、CUDA Kokkos 和 CUDA native 三方对照。
- [ ] 验证参数更新、force group、energy-only/forces-only 的行为。

**交付**：可通过 C++/Python 示例启动的最小插件和单元测试。  
**完成标准**：受支持的单元系统里能量/力与 Reference、CUDA 原生结果在规定数值误差内一致，无每步隐式 host 往返。

> OpenMM 官方插件机制支持为现有 Platform 注册**新特性对应的** KernelFactory，但不意味着可以无侵入地替换所有已有 kernel。P1 避免依赖这种未验证的全局替换能力。

### P2 — 实现首批 Kokkos 算子与 Native 对照

**目标**：评估 Kokkos 算子的正确性、可移植性和性能损失/收益。

- [ ] Bond、Angle、Torsion 依次覆盖；保留单独版本和融合版本。
- [ ] 加入轻量 custom restraint、可选全局参数（例如 lambda）和 parameter derivatives。
- [ ] 对照不同粒子索引排列、PBC、精度、energy-only、force-only。
- [ ] CUDA 路线优先；HIP 作为第二种硬件后端验证，不能只通过同机器编译证明可移植。
- [ ] 检查与原生 OpenMM bonded utilities 相比，是否确实减少 launch 或访存；**严禁只比较自己的未融合 Kokkos 与自己的融合 Kokkos，就宣称超过 OpenMM**。

**交付**：算子测试集、microbench、性能报告。  
**完成标准**：至少一个算子组合具有明确、可重复、整体测得的潜在收益；如果没有收益，保留移植性成果并停止进一步扩大改写范围。

### P3 — 统一 buffer 协议、融合与任务调度

**目标**：建立可选择执行后端和调度策略的内部框架。

- [ ] 提取 `BufferAdapter`、`StateVersion`、`DependencyGraph`、`BackendSelector`。
- [ ] 将 fusion 重点放在**低算术强度、多个小 launch、共同读入局部数据**的路径；建立 kernel fusion 前后计数。
- [ ] 保留 Native CUDA/HIP escape hatch，避免 generic abstraction 阻碍热点优化。
- [ ] 检测并尽量消除冗余 host barrier 和重复状态上传。
- [ ] 实验单 stream 与多 stream；需要 event 证明正确、profiler 证明 overlap。
- [ ] 为每一种退化情况提供 runtime fallback / feature flag。

**交付**：执行器原型、timeline profiler、backend A/B 开关。  
**完成标准**：调度器引入后的额外成本被量化；开启 fusion 后在目标场景实现端到端净收益。

### P4 — CPU/GPU 异构实验（单独分支）

**目标**：证实在哪些场景 CPU 有价值，不能凭直觉分配任务。

- [ ] 构建 `GPU-only`、`CPU-bonded + GPU-nonbonded`、`Kokkos-GPU + native GPU` 三种对照。
- [ ] 记录每步 position transfer、force merge、CPU 计算、GPU idle、sync barrier。
- [ ] 在小体系与大体系、PCIe 与高带宽互联的可能场景下分别测试。
- [ ] 只有端到端速度更快且物理结果正确，才开放自动选择；否则默认关闭。

**交付**：异构任务的收益边界与禁用条件。  
**完成标准**：给出能重现的“何时启用 / 何时不用”规则。

### P5 — OpenMM 内核改造 / 工程化决策

**目标**：决定止步于插件、保持独立优化 fork，还是有理由做更深入的原生内核接入。

| 路线 | 条件 | 结果 |
|---|---|---|
| A. 独立插件（默认） | 足以支持 custom kernels，并有实际性能或移植收益 | 与 OpenMM 主线弱耦合，成本低 |
| B. OpenMM fork | 确认必须改动既有 force pipeline、buffer 和调度内部接口 | 支持更强融合，但增加维护成本 |
| C. 全新 `KokkosPlatform` | 明确需要完全独立的 Platform，且能承担 constraints、integrators、PME 等完整实现 | 长期研究项目；**不作为 MVP** |

工程化包括：CI 矩阵、编译/运行时能力检测、ABI 兼容策略、许可证审查、性能回归门槛和公开文档。

---

## 5. 数值与物理正确性协议

### 5.1 验证维度

- 能量与每原子力：均值、RMS、最大分量误差，含相对误差与系统规模归一化。
- 单步及短轨迹：有约束/无约束，PBC/非 PBC，单精度/混合精度/双精度（按后端支持情况）。
- 物理行为：NVE 的长时能量漂移、NVT 的采样统计；不能只验证某一步的能量相近。
- 复杂状态：force group、参数变化、context reinitialize、atom reorder、restart/checkpoint。
- 对未来 ABFE/HREMD 集成：`dU/dλ` 一致性、窗口内统计量、最终自由能在独立重复的统计误差范围内一致。

### 5.2 数值误差原则

不凭空规定“所有系统绝对能量误差小于某个数”作为通用门槛：体系大小、精度模式、归约顺序、PME 与固定点累加都会影响误差。P0 根据原生 OpenMM 在不同设备/精度的正常差异建立 **per-mode tolerance**；P1 起使用同一套冻结门槛。

每次发布至少保留：

- `E_ref` / `E_new`；
- `max |ΔF|` 与 `RMS(ΔF)`；
- timestep 性能和 `ns/day`；
- 长时间能量漂移；
- 若涉及自由能，重复运行的 ΔG 和不确定度。

---

## 6. 性能基准方案

### 6.1 Baseline 不能缺席

任何性能结果都至少比较：

1. **官方 OpenMM CUDA / HIP，不改源码**；
2. OpenMM + 新插件但**不开** Kokkos/融合的控制组；
3. OpenMM + Kokkos 通用算子；
4. OpenMM + Kokkos + fusion / planner；
5. （可选）CPU/GPU 异构分支。

### 6.2 工作负载矩阵

| 工作负载 | 目的 | 主要观察项 |
|---|---|---|
| 小蛋白 / 数千原子 | 测 launch 与同步固定开销 | µs/step、launch/step |
| 约 1 万原子 | 测过渡区 | µs/step、GPU idle time |
| 约 5–10 万原子显式溶剂 | 测典型大体系 | ns/day、PME 占比、内存流量 |
| Custom restraint / 多组局域项 | 测适合融合的应用 | custom-force 总耗时 |
| 多 lambda 的 ABFE/REMD workload | 后续关联应用，不进入初期验收 | step 时间、状态更新、dU/dλ 成本 |

建议先在同一 NVIDIA GPU 固定驱动、功耗、温度、线程数和精度，保证 A/B 可比；再扩展到另一 NVIDIA 架构与 AMD HIP。每组先热身，分别测初始化/JIT 与稳态，采多次重复、记录中位数与分布，避免首次编译污染稳态指标。

### 6.3 必报指标

- `µs/step`、`ns/day`（注明积分步长和系统设置）；
- kernel launch 数 / step、kernel 时间分布、设备 idle 时间；
- `cudaMemcpy` / HIP copy 次数和数据量；
- CPU 时间、同步/事件成本、显存峰值；
- 计算输出和物理正确性；
- 编译时间、JIT 首次启动成本、二进制体积与维护复杂度。

### 6.4 性能决策规则

- **P1** 先追求正确的零复制，不要求一开始比原生 OpenMM 快。
- **P2** 若单算子提速但端到端性能下降，不能作为成功案例。
- **P3** 若经过重复测量，没有超过 run-to-run 噪声的端到端收益，则不以“加速”名义发布。
- **P4** CPU/GPU 异构需比最好的 GPU-only 路线更快，才算收益。

可将“目标场景端到端提升 5–10%”设为**探索性目标**，不是已知可实现结果，也不作为代码是否正确的判据。

---

## 7. 仓库建议结构

```text
openmm-hybrid/
├── README.md
├── CMakeLists.txt
├── cmake/
│   ├── FindOpenMM.cmake
│   └── HybridBackendOptions.cmake
├── include/hybrid/
│   ├── BackendSelector.h
│   ├── BufferAdapter.h
│   ├── ExecutionTask.h
│   └── KokkosForce.h
├── src/
│   ├── plugin/               # Force / ForceImpl / KernelFactory
│   ├── adapters/             # device pointer, context, stream, state
│   ├── kokkos/               # portable operators
│   ├── native/               # CUDA/HIP specialized implementations
│   └── planner/              # fusion, scheduling, dependency graph
├── tests/
│   ├── interop/              # P0 CUDA context/stream experiments
│   ├── unit/                 # energy/force comparison
│   ├── integration/          # OpenMM Context and Force API
│   └── physics/              # NVE/NVT and parameter-derivative tests
├── benchmarks/
│   ├── systems/
│   ├── configs/
│   └── scripts/
├── docs/
│   ├── P0_interop_report.md
│   ├── architecture.md
│   ├── numeric_validation.md
│   └── benchmark_protocol.md
└── results/                  # tracked manifests, not raw giant trajectories
```

### 构建与运行原则

- Kokkos 为**可选依赖**；关闭时现有 OpenMM 仍可正常使用。
- 每次构建固定 CMake presets、OpenMM commit、Kokkos commit/tag、编译器、CUDA/HIP toolkit、GPU architecture。
- 先支持 Linux + CUDA；HIP 和 Windows 等列为后续矩阵，避免一次摊太广。
- 所有优化由 feature flag 控制，例如 `HYBRID_ENABLE_KOKKOS`、`HYBRID_ENABLE_FUSION`、`HYBRID_ENABLE_CPU_EXPERIMENT`。
- **编译选项示意，实际名称以最终 CMake 实现为准**；不能把计划中的 feature flag 误认为现有 OpenMM 官方参数。

---

## 8. 风险清单与应对

| 风险 | 严重性 | 早期识别办法 | 应对 |
|---|---|---|---|
| OpenMM `CUcontext` 与 Kokkos CUDA runtime 不兼容 | 极高 | P0 context/stream/ptr 共享实验 | 拒绝虚假零复制；调整受控 context 方案或停在插件层 |
| force buffer 的固定点累积方式不兼容 | 高 | P1 与 native force逐项对比 | 兼容现有 buffer 协议；必要时 staging + 受控 merge |
| atom reorder 导致错误索引 | 高 | 多次重排、更新拓扑相关缓存测试 | 与 OpenMM reorder 事件/索引映射联动 |
| Kokkos 只是多一层 launch，性能下降 | 高 | P2 native baseline profiler | Kokkos 限于有价值的模块，热点保留 native |
| 数据反复跨 PCIe 导致异构无收益 | 高 | P4 transfer+sync timeline | 默认纯 GPU；异构仅条件启用 |
| PBC/parameter derivatives/force group 行为不一致 | 高 | P1–P2 状态与 API 测试 | 全面冻结数值验收测试 |
| 新旧 CUDA/HIP 版本或 OpenMM 内部 ABI 变化 | 中高 | CI 版本矩阵、锁版本 | 最小侵入插件；与 fork 保持清晰边界 |
| 大规模 fusion 导致寄存器压力和 occupancy 下降 | 中高 | Nsight/rocprof occupancy 和 spill | 拆分 kernel，按场景启停 |
| 研究范围膨胀成“重写 OpenMM” | 极高 | 每阶段复核非目标 | 阶段性 Go/No-Go，插件-first |

---

## 9. 最小可执行里程碑与 issue backlog

**M0 / Interop Feasibility**
- [ ] `#001` 锁定依赖及 native baseline
- [ ] `#002` 画清 OpenMM CUDA context/stream/buffer 生命周期
- [ ] `#003` 外部 stream + unmanaged view 原型
- [ ] `#004` 互操作 profiler / sanitizer 验证
- [ ] `#005` 输出 Go/No-Go 报告

**M1 / Working Plugin**
- [ ] `#006` Force/ForceImpl/KernelFactory 最小插件
- [ ] `#007` 一个 Kokkos GPU 力算子
- [ ] `#008` 固定点力累积与 energy buffer 对接
- [ ] `#009` forces-only/energy-only、参数更新与 PBC 验证
- [ ] `#010` 插件与原生 CUDA baseline 对照

**M2 / Performance & Portability**
- [ ] `#011` Bond/Angle/Torsion 单独实现
- [ ] `#012` Native vs Kokkos vs fused 对照
- [ ] `#013` 多体系 microbench + end-to-end benchmark
- [ ] `#014` 第二 GPU 架构验证
- [ ] `#015` HIP 移植性 smoke test

**M3 / Execution Planner**
- [ ] `#016` buffer state/version 和依赖声明
- [ ] `#017` 可关闭的 fusion pass
- [ ] `#018` stream/event 正确性检查
- [ ] `#019` profiler-driven dispatch
- [ ] `#020` 判断是否需要 OpenMM fork

### 立即动手的第一周工作包（建议，不是固定工期承诺）

1. Clone OpenMM 8.6.1 和选定 Kokkos 稳定版，编译原生 CUDA baseline。
2. 在 `CudaContext.cpp/.h` 确认 `CUcontext` 创建、current stream、buffer 和对象销毁入口。
3. 写一个不含力场逻辑的 `vector add` Kokkos kernel，在同一 OpenMM context 中验证能否读取/修改临时设备数组。
4. 扩展到一个实际 OpenMM buffer 的只读操作（避免先污染积分状态）；完成对照和工具检查。
5. 输出 `P0_interop_report.md`，然后才进入插件功能开发。

---

## 10. 项目最终成败标准

本项目成功不必意味着整个 OpenMM 被 Kokkos 替换。至少应达到其中一个明确成果，并保留可重复证据：

1. **工程成果**：稳定的 OpenMM ↔ Kokkos 零复制互操作层，能够添加可移植 Force；
2. **性能成果**：在明确的目标 workload 下，相对原生 OpenMM 的端到端净性能收益；
3. **架构成果**：可复用的执行依赖和 buffer 所有权协议，让 Native GPU 与 Kokkos 协同，而非互相复制状态；
4. **研究成果**：证明 CPU/GPU 任务划分的性能边界，解释为何某些“异步”方案无收益；
5. **可移植成果**：算子核心源码可在 CUDA 与 HIP 上稳定运行，且有正确性和性能对照。

**最终取舍原则**：如果 Kokkos 导致整体变慢，但确实改善了可移植性，也可以保留在专用模块；如果 native CUDA/HIP 在关键路径更快，就继续使用 native。**不为统一抽象而牺牲物理正确性和真实吞吐量。**

---

## 11. 官方资料与源码依据

以下链接是本计划制定时查阅的资料，具体代码以锁定的 OpenMM/Kokkos commit 为准：

1. [OpenMM releases — 8.6.1](https://github.com/openmm/openmm/releases)
2. [OpenMM Developer Guide — Writing Plugins](https://docs.openmm.org/latest/developerguide/03_writing_plugins.html)
3. [OpenMM Developer Guide — Common Compute](https://docs.openmm.org/latest/developerguide/08_common_compute.html)
4. [OpenMM Developer Guide — CUDA and HIP Platforms](https://docs.openmm.org/latest/developerguide/07_cuda_platform.html)
5. [OpenMM source — `CudaContext.cpp`](https://github.com/openmm/openmm/blob/master/platforms/cuda/src/CudaContext.cpp)
6. [OpenMM source — `CudaContext.h`](https://github.com/openmm/openmm/blob/master/platforms/cuda/include/CudaContext.h)
7. [Kokkos — Interoperability and Legacy Codes](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Interoperability.html)
8. [Kokkos — Multi-GPU Support and external streams](https://kokkos.org/kokkos-core-wiki/API/core/MultiGPUSupport.html)
9. [NVIDIA CUDA Programming Guide — CUDA Driver API Contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)

**文档说明**：本文件是实施计划和研究假设，不代表上述功能已经在 OpenMM 或此项目中实现。实际是否能够无复制共享 stream/context、是否比原生 OpenMM 快，都以 P0–P4 的实验报告为准。
