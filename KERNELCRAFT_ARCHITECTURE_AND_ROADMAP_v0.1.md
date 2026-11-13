# KERNELCRAFT

**Physics-Constrained GPU Execution Graph Compiler for Molecular Dynamics**  
**分子动力学专用 GPU 执行图编译器：总体设计、分层版本、算法与验证路线**

- 文档状态：Architecture RFC / Research Design v0.1
- 日期：2026-11-12
- 目标平台：NVIDIA CUDA；第一参考实现与 OpenMM 8.6.x 进行数值、性能对照
- 项目定位：**在物理计算定义不变的前提下，编译一个 MD step 的最优或近优 GPU 执行计划**
- 非目标：重新定义势能函数、替换 HamiltonianIR、从零复刻完整 OpenMM/GROMACS、仅仅包装 CUDA Graphs

---

## 0. 一页版：项目到底在做什么

### 0.1 核心问题

现有 MD 软件的 GPU 优化很强，但执行顺序、内存分配、kernel 粒度与外部计算模块之间的边界通常具有工程历史性。新增五个 GPU CV、一个特殊局部势、一个约束、一个观测量，往往会带来新增 launch、额外的中间张量、不可见的同步或接口拷贝。

**KERNELCRAFT 的输入**：已定义好的物理任务（Hamiltonian、状态变量、积分器、观测和采样控制）及各计算算子的能力声明。  
**KERNELCRAFT 的输出**：可执行计划，包括 kernel 组合、buffer 布局、stream/graph 拓扑、边界同步、运行时分支和性能/正确性报告。

核心约束是：

1. 不改变用户要求的物理模型与状态更新顺序。
2. 不以错误的数值近似换取未披露的性能收益。
3. 不要求所有模块都能融合：**Opaque kernel 也是合法编译单元**。
4. 不宣称所有 workload 都更快：编译器需要证明**何时值得编译、何时应当不融合**。
5. 保留逐层降级（fallback）路径，使其既可被研究验证，也可在真实 MD 工作流中使用。

### 0.2 与现有项目的关系

```text
HamiltonianIR ──────> Hamiltonian/Operator Contract
     │                 (能量、力、参数、作用域、精度语义)
     │
     └──> KERNELCRAFT: Step Specification + Capability Manifest
                         │
                         ▼
                MD Semantic Step IR
                         │
                Dependence / Effect Analysis
                         │
                Physics-safe Optimizations
                         │
                Kernel / Memory / Schedule IR
                         │
                Cost Model + Offline/Online Autotune
                         │
                         ▼
                GPU Execution Plan
                         │
                CUDA Graphs / CUDA Kernels / cuFFT
                         │
                         ▼
                State, Trajectory, Profiling Evidence
                         │
                         ▼
              THERMOSCOPE / 诊断与可信度分析

spilopelia (GPU CV / native ABI) ------> 可融合算子或 opaque device kernel
JAXPBSA / 其他 GPU 求解器 -----------> device-side plugin, 按能力边界接入
SEXTANT / MLP ----------------------> 实验性算子后端，不强制融入 MVP
```

**边界**：HamiltonianIR 负责“算的东西是什么以及是否物理等价”，KERNELCRAFT 负责“怎样计算、在哪个设备和何时执行”。数值等价不由 HamiltonianIR 的语义等价自动保证，仍须单独验证。

### 0.3 最核心的科研假设

> 显式表示 MD 领域特定的数据依赖、物理同步点和算子效应，能够在**混合局部相互作用、多 GPU CV、约束、积分与外部插件**的复杂任务中，比固定手工调度和通用图捕获产生更好的**性能—精度—内存折中**。

这是假设，不是预先存在的结论。需要用 ablation 和反例去测试。

---

# PART I：五级版本规划

## V0 · KERNELCRAFT-TRACE / 最小正确性原型

**研究目标**：证明 MD timestep 能被正确表示为带副作用和状态版本的依赖图，并能复现逐算子基线。

**范围**
- 单 GPU，固定粒子数，预先给定拓扑，无 PME/约束/压力耦合。
- 双精度或混合精度在配置中固定；先实现一个简单的 Velocity Verlet。
- 相互作用：谐键、谐角（可选）、一种截断 LJ；PBC 第一阶段可选正交盒。
- GPU CV：distance、coordination number（有明确 cutoff/smooth switching）与简化 RMSD（可先仅做观察）。
- 已实现 kernel 在 CUDA C++ 中预编译；编译器**不必立即生成新 CUDA 源码**。
- 输入为 typed step spec（C++/JSON/YAML 仅作前端表示），输出有向无环依赖图、拓扑执行序和调试 trace。

**必须实现**
1. `StateVersioning`：`pos@t`、`vel@t`、`force@t`、`pos@t+1` 明确区分。
2. `Read/Write/Atomic Effects`：自动形成 RAW/WAR/WAW 和跨设备/stream 约束。
3. `Verifier`：检测未定义读、非法覆盖、缺失 force zero、错误的依赖环、不允许的 inplace alias。
4. `Interpreter/Executor`：按依赖图发射固定的 CUDA kernel。
5. `Trace`：dump Graphviz DOT、JSON IR、时间线、每个中间 buffer 的生命期。
6. `Oracle`：同一势函数实现的 CPU 高精度参考 + OpenMM 对照（仅在力场定义可严格对齐的子集上）。

**验收**
- 物理任务的力与能量与高精度参考在预设误差预算内。
- 不使用任何 fusion，也能正确完成连续 NVE 积分与能量记录。
- 任何危险图变换都被拒绝，并有可理解的诊断信息。
- trace 能准确指出同步、数据依赖及大数组写入次数。

**V0 不是“一个很快的 MD 引擎”，而是一个可信赖的实验支架。**

## V1 · KERNELCRAFT-COMPILE / 可证明有用的单 GPU 编译器

**研究目标**：自动组合多个小型 GPU 算子，降低 kernel launch 和全局内存往返，并与仅使用 CUDA Graph 的方案区分。

**新增能力**
- 两种 kernel lowering：预编译模板实例化、NVRTC JIT（后者可采用 CUDA 12.9 支持范围内的接口）。
- Operator Fusion：elementwise、同一粒子 gather 的重复局部几何、若干 per-particle force/observer、局部 CV 计算。
- Memory Planner：buffer liveness、arena allocation、类型/对齐、别名合法性、persistent buffer 管理。
- CUDA Graph Executor：静态 graph 定义/实例化/复用；graph update 与重建策略分离。
- Cost Model v1：kernel launch 成本、global memory traffic、register/shared-memory pressure、occupancy 的简化估计。
- `no_fuse`、`no_reorder`、`deterministic`、`recompute_allowed` 等约束。
- 全量 fallback：任何算子均可退回 unfused CUDA kernel。

**第一篇论文最小实验单元**
- 一个基础单 GPU MD 系统 + 0、2、8、32 个 GPU-local CV/辅助势（数量是实验条件，不是预设真实应用必需数量）。
- 比较 `unfused` / `CUDA Graph only` / `fusion only` / `graph+fusion` / `graph+fusion+memory planning`。
- 报告 kernel 数量、DRAM bytes、寄存器、local spill、p50/p95 step latency、GPU memory peak 和计算正确性。
- 必须存在一个**负例**：融合使得性能更差（例如寄存器溢出），而 cost model 选择保留 kernel 边界。

**验收**
- 编译器能根据不同 CV 组合生成不同执行计划，而不是只调用几套手写方案。
- 基础物理测试通过；数值偏差随每种优化可归因。
- 编译时间和 warm-up 次数计入收益计算，不能只展示 steady-state。

## V2 · KERNELCRAFT-MD / 能处理真实 MD step 的编译系统

**研究目标**：引入不规则邻居表、约束、PME、真实生物分子体系；从 toy speedup 走向 MD 可用性。

**新增能力**
- `NeighborListIR`：构建/检查/使用/失效规则；verlet skin 和 buffer 容量检查。
- `ConstraintIR`：SHAKE、SETTLE、RATTLE 等作为带收敛条件的受限算子；首先可 opaque，随后针对固定规模模式优化。
- `PMERegion`：charge spreading → FFT → reciprocal-space multiply → inverse FFT → interpolation/gather；cuFFT 是不透明库算子，不要求 FFT 与其他代码合并。
- `StepVariant`：regular、neighbor rebuild、output step、global reduction、lambda update（选择性支持）。
- `Graph Family Cache`：多个已实例化执行图；只在真实合法边界切换。
- `ReductionIR`：能量、virial、RMSD/拟合、最大位移等全局归约；确定性模式。
- 更完整的物理测试：蛋白-水、带盐溶液、小体系脂膜蛋白。

**架构上的关键决定**
- 允许阶段化执行和不得融合的 barrier：PME FFT、全局归约、约束迭代、邻居表重建。
- GPU Graph 可以包含多个 kernel 和 library nodes；**Graph replay 并不意味着单一 kernel**。
- 不能在没有合法数据依赖证据时提早使用 force、修改积分顺序或者延迟约束。
- 不强求所有 MD 特性皆可运行；先定义严格的 supported-subset matrix。

**验收**
- 对齐 OpenMM 参数下的静态力/能量验证、最小化与 NVE 轨迹统计验证。
- 有 PME 和约束的真实体系能够稳定运行，避免因 graph cache/neighbor 逻辑偶发错误。
- 生产级输出：能量、温度、坐标、速度、约束残差、异常事件与 profiling data。

## V3 · KERNELCRAFT-ADAPT / 自适应调度与跨模块编译

**研究目标**：在不牺牲物理约束的条件下，自适应地选择图变换；支持真正的外部设备侧插件组合。

**新增能力**
- 多目标 AutoTuner：考虑 step latency、内存峰值、编译摊销、数值容差、重现性级别。
- `Plugin Capability Contract`：插件导出设备接口、输入输出区域、副作用、是否可融合、同步要求、生命周期。
- Opaque CUDA plugin、inlineable CUDA device function、JIT-generated operator 三类接入。
- 面向固定真实工作负载的 online specialization：若收益超过重新编译/切图成本才替换执行计划。
- `Physics-aware Verifier`：语义证据与数值实验双通道；拒绝未知效应的非法跨模块融合。
- `Explain Plan`：为什么融合，为什么禁止，为什么用了某个精度，优化前后预计/实际收益与误差。
- 可选支持多个 `lambda` 的相关 execution plan（ABFE/H-REMD 由外层 sampler 决定何时切换状态）。

**验收**
- 不针对某一个 CV 手工写死特殊路径，能处理未出现在训练集中的新算子组合。
- 与内建 kernel、外部 CUDA plugin、OpenMM 风格 opaque kernel 在相同图上共存。
- 能主动拒绝性能/精度不达标的 candidate，提供有意义的 fallback。

## V4 · KERNELCRAFT-DISTRIBUTED / 跨 GPU 与跨引擎的执行计划编译

**研究目标**：在单 GPU 系统研究成果稳定后，扩展到通信、域分解和异构 executor 的组合。

**新增能力（选做，非第一阶段承诺）**
- Device topology / NVLink / PCIe / InfiniBand awareness。
- Domain-decomposition 数据流、halo pack/unpack、通信启动与完成事件、PME 转移。
- GPU-initiated communication 的 backend（NVSHMEM 等）与 MPI fallback。
- 不同 GPU 上的任务划分、stream assignment、跨设备 graph boundary。
- Operator placement：尽可能不改变数值定义地放置不同算子（计算强度、数据局域性、网络开销）。
- 更严格的分布式确定性/归约策略和拓扑相关的调度成本模型。

**V4 的最大风险**：GROMACS 在多 GPU 通信优化上已有深厚积累。KERNELCRAFT 不能仅仅复制 halo kernel fusion；它需要证明：**跨算子、跨插件、跨同步阶段的组合优化具有额外价值**。

---

# PART II：编译器总体架构

## 1. 五层 IR，而不是把 CUDA Graph 当 IR

| 层 | 名称 | 核心对象 | 目的 |
|---|---|---|---|
| L0 | Physical/Capability Contract | Hamiltonian hash、force/energy operator、units、precision、side effect、unsupported flags | 已定义的物理任务输入及模块能力验证 |
| L1 | MD Step IR | state versions、force evaluation、integration stage、neighbor state、constraint、observable、external control | 保留 MD 时间与物理语义 |
| L2 | Operator/Dataflow IR | typed buffers、gather/scatter、reduce、atomic accumulate、FFT、opaque call、memory effects | 构造可分析的细粒度依赖图 |
| L3 | Kernel & Schedule IR | fusion groups、launch geometry、memory arena、streams、barriers、graph variants | 执行策略搜索空间 |
| L4 | Executable Plan | cubin/PTX、CUDA graph exec、persistent memory、tuning record、fallback | 实际运行、监测、可复现 |

### 1.1 L1：MD 语义状态

每个读取和写入的对象都拥有时间与版本标签，示例：

```text
positions(t)        : DeviceArray<Vec3, N>
velocities(t)       : DeviceArray<Vec3, N>
forces(t)           : DeviceArray<Vec3, N>
neighbor_list(epoch) : CSR/TilePairs, valid_for positions(t)
constraint_state(t) : ConstraintMetadata
box(t)              : Mat3
rng_state(step)     : Counter/StreamState  # 只有随机积分器需要
```

在 IR 中，`positions(t+1)` 不能自动与 `positions(t)` 合并为可覆盖的同一缓冲区。只有 liveness/alias pass 在证明旧版本不再使用且相应异步 kernel 已完成后才允许复用地址。

### 1.2 L2：算子的效应模型（编译器能否可信的关键）

每个算子至少提供：

```text
OperatorDescriptor {
  name, version, physical_contract_id
  inputs:  [BufferView<T, Region, Version>]
  outputs: [BufferView<T, Region, Version>]
  effects: {Read, Write, AtomicAdd, Reduce, MutateState,
            ReadRNG, UpdateRNG, HostCallback, ExternalSync}
  domain:  {PerParticle, PerBond, PerPair, PerBlock, Global, External}
  math:    {differentiable, conservative_force, precision_policy,
            unit_contract, accumulation_policy}
  exec:    {inlineable, capturable, reentrant, stable_addresses,
            deterministic_level, temp_bytes, scratch_lifetime}
  guards:  {topology_epoch, neighbor_epoch, shape_bounds,
            parameter_epoch, constraint_tolerance}
}
```

不能只分析 tensor shape：例如多个力算子写向同一 `force` buffer，需要判断是安全的原子累积、先分开计算再稳定归约，还是必须先清零再合并。一个没有声明 effect 的 plugin 在默认模式下视为 `opaque + synchronization boundary`，**不能靠猜测融合**。

### 1.3 L3：执行图不是全能的

```text
[Zero forces]
      |
      +---------------------+--------------------+
      |                     |                    |
  [Bonded]             [Nonbonded]          [Local CV]
      |                     |                    |
      +---------[Force accumulation]-------------+
                              |
                        [Integrator A]
                              |
                     [Constraint positions]
                              |
                     [Neighbor validity]
                              |
       +----------------------+---------------------+
       |                                            |
   [Regular step]                             [Rebuild step]
       |                                            |
       +----------------------+---------------------+
                              |
                       [Force at new x]
                              |
                     [Integrator B / RATTLE]
                              |
                     [Observer if scheduled]
```

这是概念层示意，具体 Velocity Verlet 的 force staging 与初次 force 计算要根据实际积分器实现展开，不能把 `Integrator A/B` 当成任意可交换阶段。

---

## 2. 编译 Pipeline 的 pass 序列

```text
Parse/Import
  -> Contract validation
  -> Shape/Unit/Precision inference
  -> State SSA / Epoch assignment
  -> Effect & Alias analysis
  -> Physical legality verification
  -> Dependence DAG construction
  -> Canonicalization / Common subexpression detection
  -> Fusion candidate generation
  -> Memory lifetime and placement
  -> Schedule & Graph partition search
  -> Hardware cost model
  -> Candidate codegen / library binding
  -> Numerical test gate
  -> Profile / autotune
  -> Plan selection + cache
  -> Executable graph + fallback plan
```

**执行前的静态检查与运行时守卫相互补充**。静态编译只能知道 shape bounds、力场/插件声明和依赖类型；邻居表是否失效、约束是否收敛、参数是否被更新等需要运行时监测或有数学依据的预先策略。

### 2.1 合法优化与非法优化

**通常可能合法（仍需检验）：**
- 同一坐标版本上的独立局部 CV 合并读取；
- 相邻 elementwise 变换 fusion；
- 不引入先前数据依赖的 observer reduction 延后到既定输出边界；
- 将短生命周期 intermediate 保存在 register/shared memory（资源预算允许时）；
- 在不同 GPU stream 上并行安排彼此无依赖的力分量。

**默认不合法或必须额外证明：**
- 在完成位置约束之前计算应使用约束后位置的 force；
- 把依赖全局 RMSD/Kabsch fitting 的 CV 当作纯 per-particle kernel；
- 随意改变势能计算的 cutoff、邻居表有效期或 PME 分解；
- 不顾浮点舍入直接声称 force accumulation 的不同次序 bitwise equivalent；
- 把依赖随机数状态更新的节点自由重排；
- 在未知副作用的外部插件前后删除同步；
- 把 host callback 自动转换为 device kernel 而不改变插件实现。

---

# PART III：重点算法

## 3. Kernel Fusion：不仅要会合，更要会拒绝

### 3.1 Fusion 分类

**F1：Elementwise fusion**  
`scale -> clamp -> transform -> write`，最容易，收益主要来自减少 global memory traffic。

**F2：Shared gather fusion**  
多个局部 CV 复用原子坐标/邻域；例如同一原子附近的距离、contact、coordination number、局部几何表征。需要分析访问集合和线程映射。

**F3：Shared force accumulation**  
多个小的局部势共同产生 force。可能共享加载，但若输出冲突大量增加，反而不值得融合；要比较 atomic、分离 scratch + reduction、固定点积累方案。

**F4：Integrator-side fusion**  
速度半步更新、位置更新、周期包裹的某些局部操作可合并，但与 constraint / force dependency 之间必须切开。

**F5：Reduction-aware fusion**  
RMSD 中心、协方差、global norm、能量归约等先形成 partitioned partial aggregates，再作跨 block reduction；仅在严格满足 block 内条件时做单 kernel 方案，不能假设普通 block 能进行跨 block 同步。

**F6：Library boundary optimization**  
围绕 cuFFT 的前/后处理融合与 scratch 复用，而不是声称重新融合 FFT 内部所有步骤。

### 3.2 Fusion Candidate 的资源模型

对候选组 `G` 估计：

```text
Benefit(G) ≈ saved_launch_overhead
           + saved_global_memory_traffic / effective_bandwidth
           + saved_intermediate_storage
           - additional_register_spill
           - occupancy_loss
           - increased_divergence
           - synchronization_penalty
```

这不是可直接当作准确 latency 的万能线性公式；它是用于候选筛选的 **heuristic**。最终必须通过硬件实测决策。

决定 fuse 必须满足：
1. DAG/效应/物理约束合法；
2. code size、registers/thread、shared memory、block topology 合法；
3. graph replay 与参数更新合法；
4. 预估可获益，且 sample profiling 没有拒绝它；
5. Numerical Gate 通过。

初始算法：greedy pairwise merging + beam search（候选宽度可配置）；避免在 V1 引入巨型 ML cost model。V3 再研究 Bayesian/learned cost model，并与简单 heuristic 作公平 ablation。

### 3.3 关键失败情形

- 过度 fusion 使 register pressure 上升，甚至造成 local memory spill。
- 原本可并行执行的 force kernels 被强行合并后串行化。
- 重复 work 为了减少 launch 被反而多算一次。
- 小系统 kernel launch 优势大；大系统的 memory/compute 更可能主导。
- 不同 CV 的并行粒度相差很大（per bond / per particle / per pair）。
- Kabsch、FFT、RATTLE 等具有全局或迭代性依赖，形成天然分区点。

**研究价值之一：编译器能系统性地辨认这些反例。**

## 4. GPU Memory Planner

### 4.1 内存类别

| 类别 | 示例 | 策略 |
|---|---|---|
| Persistent State | x, v, box, masses, parameters | 跨 graph replay 地址稳定，版本管理 |
| Persistent Topology | bonds, exclusions, neighbor tiles | 由 topology/neighbor epoch 失效 |
| Temporary Stage | force component、CV partial、constraint scratch | liveness reuse、alignment-aware arena |
| Library Workspace | cuFFT plan/scratch | 单独生命周期，respect library API |
| Host-visible Output | observations、checkpoints | 批量拷贝，避免每步 host sync |
| JIT Artifact | PTX/cubin, launch metadata | 磁盘 cache 与 schema/version 校验 |

### 4.2 必须解决的四个冲突

1. **Reuse vs. concurrency**：两个 stream 上看似顺序不重叠的 buffer，可能真实执行同时存在；应以 happens-before 而非 source order 判定可复用。
2. **Stable pointer vs. pool compaction**：CUDA Graph 捕获并复用设备地址；不能为了整理内存而随意迁移仍被 graph 引用的 buffer。
3. **Force zero vs. accumulation**：force buffer 清零必须在所有写入之前；按 accumulation policy 决定 fixed-point / float/double 与 overflow guard。
4. **Scratch vs. correctness**：超出预设邻居/constraint scratch 容量必须安全停止、扩容并重建图，不能越界写入。

### 4.3 布局优化

- AoS / SoA / AoSoA 的选择作为 tunable layout，而不是固定结论。
- 3-vector 如何 padding 到 4 元，以及与 OpenMM 的内存格式转换，单独计成本。
- 若两个算子要求不同的布局，编译器比较 `convert once + reuse` 与每次 gather 的成本。
- `BufferView` 必须声明 stride、alignment、dtype、lifetime、device、owner、alias region。

## 5. CUDA Graph & Runtime Specialization

### 5.1 Graph family

```text
G_regular        : 可复用的常规 step
G_neighbor_check : 邻居有效性检查（如执行策略需要）
G_rebuild        : rebuild neighbor lists + dependent buffer updates
G_observe        : 特定频率的 observable / energy output
G_parameter      : Hamiltonian 参数或 lambda 更新后适用的执行路径
G_checkpoint     : 仅在状态一致性边界执行的 checkpoint
```

图的种类不是对外承诺一一对应一次 `cudaGraphLaunch`。允许由一个高层执行计划协调多个 CUDA Graph、opaque library call 或较少数 standalone launches；真正优化对象是整步 wall time。

### 5.2 Neighbor list 的安全策略

- 初版采用预定义 rebuild interval + conservative skin bound 的支持子集，或每次检查最大位移是否触发 rebuild；若无法证明安全，不能跳过检查。
- 可由 GPU kernel 输出 `displacement_exceeded` flag；flag 消费必须遵守 host/device 同步规则。V2 可以在安全的 step boundary 选择不同 graph。
- 更复杂的 device-side conditionals 仅在工具链及实际 CUDA Graph 节点能力满足时使用，不应依赖“所有运行时任意分支都能捕获”的错误假设。
- 当粒子数/邻居容量变化、势函数/参数布局变化、图拓扑变化时，区分 node-parameter update 与完整 graph re-instantiation。
- 对带 graph 的长轨迹，监测 graph cache miss、recapture 次数和累计 wall time。

### 5.3 CUDA Graph 的价值和局限

Graph replay 主要减少重复 launch setup、CPU driver 调度与某些依赖处理开销，**并不会凭空消除 kernel 之间的全局内存通信**。Fusion/Memory Planner 是独立 pass，必须单独做 ablation。

CUDA runtime graph 更新只能覆盖文档允许的节点参数变动；改变 graph 拓扑可能需要重新实例化。捕获外部库调用前必须逐项验证其 graph capture 兼容性及内部临时内存生命周期。

## 6. AutoTuner：物理约束下的多目标搜索

### 6.1 搜索变量

- block size / grid policy / warp count；
- fusion partition；
- per-operator memory layout / force accumulation path；
- one vs multiple streams；
- CUDA Graph variant choices；
- reductions（固定树、可重现模式、非确定模式）；
- specialized shape thresholds；
- opaque plugin placement；
- 可选 JIT 特化（constant parameters、small fixed bond neighborhoods）。

### 6.2 优化目标

对指定运行长度 `Nsteps`，优化总成本，而不是只优化预热后的一个 kernel：

\[
T_{\mathrm{total}}=T_{\mathrm{compile}}+T_{\mathrm{instantiate}}+T_{\mathrm{warmup}}+N_{\mathrm{steps}}T_{\mathrm{step}}+T_{\mathrm{rebuild}}+T_{\mathrm{I/O}}.
\]

约束：

\[
\begin{aligned}
&\epsilon_{E}\le \tau_E, \quad \epsilon_F\le \tau_F,\\
&\mathrm{constraint\_residual}\le\tau_c,\\
&M_{\mathrm{peak}}\le M_{\mathrm{budget}},\\
&\mathrm{all\ physical\ and\ effect\ constraints\ satisfied}.
\end{aligned}
\]

`epsilon` 以及 `tau` 的具体定义必须在 benchmark spec 中声明，不能混用 absolute 和 relative tolerance。

**Pareto 结果**：最快 / 低内存 / 可重复 / 高精度。`--mode=fast|balanced|reproducible` 是用户策略，不应偷偷改变 Hamiltonian 定义。

### 6.3 调参的防偏置机制

- 使用独立 training/tuning/held-out workload。
- 编译器不得把 test case 名称映射到手写计划。
- tuning 的 measurement 记录运行次数、分布、GPU 温度、clock、占用情况与随机顺序。
- 在线重编译仅当预期剩余步数足以摊销编译与切换成本；否则保留原计划。

---

# PART IV：MD 特定难题

## 7. 正确实现积分器与约束

### 7.1 Velocity Verlet（无约束、固定质量）的精确分期

\[
\begin{aligned}
\mathbf{v}_{t+1/2}&=\mathbf{v}_t+\frac{\Delta t}{2}\mathbf{M}^{-1}\mathbf{F}(\mathbf{x}_t),\\
\mathbf{x}_{t+1}&=\mathbf{x}_t+\Delta t\mathbf{v}_{t+1/2},\\
\mathbf{F}_{t+1}&=\mathbf{F}(\mathbf{x}_{t+1}),\\
\mathbf{v}_{t+1}&=\mathbf{v}_{t+1/2}+\frac{\Delta t}{2}\mathbf{M}^{-1}\mathbf{F}_{t+1}.
\end{aligned}
\]

注意：可以复用前一次 step 结束时的 `F_t`，但必须追踪它对应的坐标版本、force-group 状态和参数 epoch；有 lambda 更新、外部 bias 或 neighbor invalidation 时必须重新判定有效性。

### 7.2 约束属于语义 barrier

- SHAKE/SETTLE 类型的位置约束一般位于位置预测后的合法位置；
- RATTLE/速度投影位于需要它的速度更新之后；
- 具体算法可能进行迭代、误差控制及失败处理；
- 不允许简单把约束 kernel 与任意位置更新合并后宣称语义不变。

V2 先将成熟约束实现作为 opaque kernel region。之后选择特定簇（如独立水分子 SETTLE）优化，但约束残差与能量守恒必须继续验收。

### 7.3 复杂积分器扩展

Langevin、BAOAB、MTS/RESPA、thermostat/barostat、H-REMD 等推迟到 V3/V4；其 RNG、时间分期、状态 swap 与 Hamiltonian update 是新的语义类型，不应直接重用无噪声 Velocity Verlet pass。

## 8. CV 的图级编译

### 8.1 CV 分成几类

| 类型 | 算子结构 | Fusion 判断 |
|---|---|---|
| Distance / angle / torsion | 小规模局部 gather + 几何计算 | 强候选；反向梯度也可共享加载 |
| Coordination/contact | 邻域扫描 + sigmoid/switching + sum | 根据邻域布局，决定 per-atom 与 segmented reduce |
| Center of mass | 局部聚合/全局 reduce | 通常两阶段，后续 reuse 结果 |
| RMSD (Kabsch) | centroid + covariance + 旋转求解 + residual | 有全局依赖；不能随意融合成单普通 kernel |
| Path CV / collective geometry | 多个 RMSD / softmin / weighted reduce | 值得研究 shared alignment、缓存及融合阶段 |
| Energy-derived CV | 需要能量/力的一部分计算图 | 必须验证兼容的 force group 和导数语义 |
| External MLP force | opaque/lowerable network graph | 前期当独立 kernel region，禁止默认任意融合 |

### 8.2 推荐首批 CV 套件

1. distance + harmonic restraint + analytic gradient；
2. angle/dihedral + harmonic/periodic bias；
3. smooth contact/coordination number（含 analytic gradient）；
4. RMSD（translation + rotation alignment，分阶段优化）；
5. 多 CV 组合并行（2、8、32 个算子）与其梯度累计；
6. 后续加 `path CV + multiple RMSD` 作为真正具有全局同步挑战的场景。

先实现物理上真实会用到的 bias force，而不是只计算 CV 值：observer-only kernel 容易获得漂亮但并不能说明增强采样加速的数字。

## 9. PME 与全局依赖

适合把 PME 看成 **opaque library region + 可编译的前后处理**：

```text
Particle charges/positions
     -> charge assignment (spread)
     -> forward FFT [cuFFT boundary]
     -> reciprocal-space influence multiplication
     -> inverse FFT [cuFFT boundary]
     -> field/force interpolation
     -> force accumulation
```

- FFT 的内部并行与全局同步由库管理；KERNELCRAFT 优化 FFT 以外的边界、buffer reuse、stream/graph scheduling。
- 必须保持 Ewald 参数、grid、order、PBC convention、self/exception corrections、precision 的一致性。
- PME 与 direct-space force 可以按实际依赖并发，但不能在未完成各自 force contribution 时积分。
- 初版不对 FFT 做自研替代，不急着整合多 GPU PME decomposition。

## 10. 多状态自由能与采样工作流

针对 ABFE、不同 lambda window、H-REMD、umbrella：

- `HamiltonianParameterEpoch`：明确当前 lambda、softcore 参数、特殊对角项和充电方案；
- `StepPlan(lambda_i)`：同一力场结构不同参数可能复用同一 executable graph，也可能需要更新 node parameters；
- `SwapBoundary`：交换发生时需要正确地同步坐标/速度/参数/温度定义，并使 force cache 失效；
- `Observability`：能量差矩阵和 CV/偏置输出不必每步回传主机。

**原则**：KERNELCRAFT 优化每个合法状态下的计算，不能重新解释接受率、热浴或 λ 耦合采样规则。让 sampler 成为独立的高层控制者。

---

# PART V：工程实现、对接方案与 API

## 11. OpenMM 对接：分清便利性与调度权

### 路径 A：外部 reference oracle（V0 必需）

用 OpenMM 8.6.x 的 CUDA 后端生成对应的能量/力和轨迹统计参考。KERNELCRAFT 首先实现自己的最小执行循环。优点是可以完全掌控执行图；缺点是必须明确限制支持范围。

### 路径 B：OpenMM 插件实验（V1/V2 可并行）

通过 OpenMM 平台的扩展接口或可编译的 CUDA 插件接入一个 KERNELCRAFT operator group，例如一组 GPU CV/势。可以检查 device buffer layout、launch overhead、与系统原有 forces 的兼容性。

**但普通 Force plugin 并不自动拥有 OpenMM 整个 timestep 的全局调度权。**因此插件内加速不等于已经实现了全步编译器。如果需要完全控制全部 force、constraint、integration 与 graph family，必须实现更深的 backend integration 或自己的 step executor；不应混淆这两种成果。

### 路径 C：专用执行后端（V2/V3）

让 KERNELCRAFT 的 runtime 拥有完整 step executor。OpenMM 可作为模型/拓扑输入及 reference，具体哪些直接复用其 C++ 内部 CUDA kernel 需视 ABI、内存布局、版本与许可评估。内部头文件不应视为跨版本稳定 ABI。

### 11.1 Device-side Plugin Contract（示意接口）

```cpp
struct DeviceOperatorManifest {
    const char* name;
    uint32_t abi_version;
    uint32_t physical_contract_version;
    bool graph_capturable;
    bool inlineable;
    bool deterministic;
    bool requires_exclusive_stream;
    uint64_t side_effect_flags;
    size_t (*scratch_bytes)(const ShapeInfo&);
    bool (*validate)(const RuntimeShape&, const PrecisionPolicy&);
};

// 非完整 API；实际需要 C ABI、ownership 和错误传播定义。
struct DeviceOperator {
    DeviceOperatorManifest manifest;
    void (*enqueue)(CudaStreamHandle, const BufferBindings&, DeviceScratch&);
};
```

**不能直接接受任意 GPU function pointer 后假定安全**：需要 ABI 版本、type/shape contract、CUDA context ownership、plugin error channel、资源声明、线程安全和 graph-capture 保证。

## 12. 工程模块划分

```text
kernelcraft/
  include/kernelcraft/             # Public typed API, versioned plugin ABI
  src/frontends/                   # HamiltonianIR adapter, step DSL, import
  src/ir/                          # MD Step IR, Operator IR, Graph IR
  src/analysis/                    # alias, effect, state SSA, epochs, legality
  src/passes/                      # canonicalization, fusion, memory, scheduling
  src/cost/                        # analytic model, profiler measurements
  src/autotune/                    # search, validation gate, cache
  src/backends/cuda/               # kernel launch, NVRTC, nvJitLink (optional)
  src/backends/cuda/graphs/        # graph family cache, instantiation, update
  src/backends/cuda/memory/        # arena, lifetime, persistent state
  src/operators/                   # bonded, LJ, CV, integration, reductions
  src/opaque/                      # cuFFT, OpenMM kernel wrappers, plugins
  src/runtime/                     # execution, event handling, fallback
  src/verification/                # numerical tests, conservation, gradient
  python/kernelcraft/             # Python DSL/benchmark orchestration (optional)
  tests/ir/                        # pass and legality tests
  tests/kernels/                   # kernel-level accuracy/edge tests
  tests/md/                        # trajectory and constraint tests
  tests/graph/                     # graph update, recapture, guard, lifetime
  benchmarks/micro/                # launch, CV, fusion, DRAM, reduction
  benchmarks/md/                   # physically aligned MD systems
  benchmarks/combinations/         # held-out operator compositions
  examples/                        # minimal MD, CV-bias, PME, ABI plugin
  tools/                           # trace viewer, plan explainer, DOT export
  docs/                            # architecture, supported matrix, RFCs
```

### 12.1 语言/构建选择

- C++20 + CUDA C++ 用于 IR/runtime/backend；CMake + CTest。
- Python 只作为任务表达与 benchmark control；**不能进入每 timestep 的关键路径**。
- V0 固定 CUDA 源码离线编译；V1 加 NVRTC；nvJitLink LTO 作为可选优化而不是实现前提。
- 先不要同时建 LLVM/MLIR dialect、Triton 后端、CUDA 后端三套同义实现。只有遇到需要跨语言 lowering、复杂 SSA 变换或多后端迁移的实际证据，再评估 MLIR。
- 生产构建必须可配置 `CUDA_ARCHITECTURES`，cache key 包含架构、driver/toolkit/compiler、IR/pass版本和精度策略。

> 注(2026-11-12,V0 偏离记录):V0 的 IR/分析/Verifier 以 **Python** 实现 + CUDA C++ 执行器(用户定,见 molink 仓 `docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md`);"Python 不进每 timestep 关键路径"不变(分析层属离线编译路径)。C++20 面向 V1+ 的 runtime/backend。

## 13. 一个可执行任务描述示意

以下为提案 DSL，非已实现 API：

```yaml
system:
  topology: protein_water.pdb
  force_model: imported_hamiltonian_contract
  pbc: orthorhombic
  precision: mixed
  cuda_device: 0

integrator:
  type: velocity_verlet
  dt_ps: 0.002

operators:
  - {name: bonded, backend: built_in}
  - {name: cutoff_nonbonded, backend: built_in}
  - {name: cv_distance, atoms: [42, 78], bias: harmonic}
  - {name: cv_contacts, selection: active_site, bias: harmonic}

execution:
  optimization: balanced
  graph_replay: enabled
  fusion: auto
  memory_planner: enabled
  determinism: run_to_run
  unsafe_reassociation: false
  on_failure: fallback

validation:
  compare: openmm_oracle
  energy_and_force: enabled
  nve_drift: enabled
  validate_every_plan: true
```

重要：文件中的 `topology` 与 OpenMM 读入格式仅为 DSL 样例。要运行需要实装对应的 parser、parameter importer、force definition verification。

## 14. 计划解释能力（强烈建议作为核心功能）

每个执行计划输出：

```text
Plan #0042: RTX 5090, N=18,432
  Source operators: 24
  Kernel launches (logical): 18 -> 11
  CUDA Graph nodes: 13
  Fusion groups: 4
  Estimated DRAM traffic: ...
  Measured step p50 / p95: ...
  Peak scratch: ...
  Register spill: detected? ...
  Numerical mode: run_to_run / mixed precision
  Optimizations rejected:
    - RMSD + per-particle force: global reduction boundary
    - PME FFT + reciprocal multiply: opaque cuFFT interface
    - contact + neighbor rebuild: stale-neighbor hazard
  Validated contract hash: ...
  Fallback plan: #base
```

所有性能数字来自 profiler，不应编造；上面 `...` 是留待真实测量的字段。

---

# PART VI：验证与论文设计

## 15. 四条正确性证据链

### 15.1 Static physics/IR verifier

- units、precision、shape、state version、parameter epoch；
- read/write/atomic conflicts；
- relative force order 与约束阶段；
- neighbor validity 与 cutoff/switching 约定；
- RNG stream 和 external side effects。

### 15.2 Numerical differential testing

- 单算子势能与 analytic force；
- finite difference 验证 `F = -∇U`（固定参数和非奇异构型）；
- 同一输入状态对比 OpenMM 与高精度 reference（只在严格参数对齐的 subset）；
- identity transform/no-fuse and fused numerical comparison；
- 保守力/约束动力学和非保守外力分别测试，不错误套用 NVE 判据。

### 15.3 Trajectory/statistical tests

- 对无 thermostat、无 barostat 的 NVE 系统测能量漂移（报告时间长度、步长、漂移估计方法与置信区间）；
- 约束长度残差与速度正交条件；
- NVT/NPT 若将来实现，测目标温度/压强及分布，不用简单 NVE 约束替代；
- 长轨迹微小数值扰动会造成混沌分岔，不能要求所有坐标长时间逐位相同；需要比较统计物理量。

### 15.4 Runtime failure/guard tests

- 邻居表越界、容量溢出、rebuild 触发；
- graph parameter update 与 recapture 次序；
- force buffer aliasing、跨 stream 生命周期；
- kernel 异步出错后的诊断与安全停止；
- 参数变化导致 force cache 无效；
- graph cache 切换、再次加载 JIT binary、无效 plugin manifest。

## 16. Benchmark 设计（必须公平）

### 16.1 Baseline matrix

| 编号 | 执行条件 | 证明什么 |
|---|---|---|
| B0 | OpenMM original CUDA backend（匹配体系/条件） | 主流真实参考 |
| B1 | KERNELCRAFT unfused, ordinary launches | 基础后端的原始性能 |
| B2 | KERNELCRAFT unfused + CUDA Graph | 单纯 graph replay 收益 |
| B3 | KERNELCRAFT fusion + ordinary launches | 单纯 kernel fusion 收益 |
| B4 | fusion + graph | 两者叠加效果 |
| B5 | fusion + graph + memory planner | 内存规划价值 |
| B6 | B5 + autotune | 自动编译与手工规则差异 |
| B7 | GROMACS GPU-resident + CUDA Graph（支持同等物理任务时） | 与已成熟 MD 引擎对照 |

OpenMM 和 GROMACS 不具备同一功能组合时，不能将“功能缺失”当作“性能落后”。对于可对齐的通用基准，尽量匹配 force-field 参数、cutoff、PME 误差、约束、precision、thermostat、邻居 rebuild 与硬件；若无法完全对齐，应分栏报告并注明限制。

### 16.2 Workload matrix

**W0：Pure scheduling sanity**  
大量极小局部几何算子，突出 launch cost，但不得将此假想 workload 当成应用级 speedup 的全部证据。

**W1：Small protein in water**  
数千至数万原子；逐步加入 0/2/8/32 个 CV；先 cutoff、后 PME/constraints。

**W2：Membrane protein / hSERT-style**  
十万原子量级（按真实系统确定），有水脂质、PME、约束，比较附加多个 site-specific CV 的边际成本。

**W3：Biased sampling / umbrella**  
CV 值和导数确实参与 force evaluation；记录真实 bias-enabled timestep。

**W4：Multi-state / ABFE**  
λ 更新、力参数变化、计划复用、graph update / recapture 开销；不将外层 sampling 吞进单个 graph 并改变算法。

**W5：Negative controls**  
GPU-bound 大体系、显著寄存器压力、PME/FFT 占主导、极少 CV；验证系统会拒绝无收益的 fusion。

### 16.3 每项测试的必报指标

- `μs/step`: p50、p95，另报告长时间均值、steady state、包括输出的整体 throughput；
- `ns/day` 仅在步长和物理仿真设置可比时使用；
- GPU kernel launch count、CUDA graph node count、graph recapture rate；
- CPU submit/driver overhead、GPU duration、critical-path latency；
- DRAM bytes、registers/thread、local spill、achieved occupancy（有 profilers 时）；
- GPU memory peak + persistent/scratch breakdown；
- JIT compile/instantiate/warm-up/first-step latency；
- 同一配置至少多个独立重复，报告离散性；
- energy / force errors、constraint residual、NVE drift / statistical observable discrepancy；
- 记录 GPU 型号、驱动、CUDA、OpenMM、GROMACS、时钟/功耗条件。

### 16.4 硬件测试层级

- 单 GPU 开发：RTX 5090 或 RTX PRO 6000 Blackwell；
- 跨架构：RTX 4090 / RTX 3090（检查模型是否泛化，不承诺相同参数最优）；
- 高带宽 GPU：H200、A100（测试 memory-bound 不同表现）；
- 多 GPU 测试仅在 V4 有真正完整实现后执行。

注意：这些是**建议测试层级**，并非已经取得的性能结果。

## 17. 论文贡献：怎样避免“又一个加速框架”

### Paper A（V1–V2 可形成）：Physics-Constrained Execution Graph Compilation for Composable Molecular Dynamics Workloads

**主张**：对具有不同计算粒度和全局依赖的 MD 算子组合，领域语义图与自动 kernel partition 相比仅使用通用 CUDA Graph，能在可验证数值约束下产生实测收益。

**必须有的贡献**
1. MD-specific effect/state/epoch IR + 合法性检查；
2. 融合与调度代价模型、拒绝不当 fusion 的算法；
3. 多组合、多体系、多硬件的自动优化与 ablation；
4. 物理一致性和数值模式作为实验一等公民。

### Paper B（V3）：Physics-Aware Autotuning of Cross-Module GPU Workflows

**主张**：在支持不同独立插件及多个精度/重现性要求时，自适应、多目标的执行图编译比固定全局策略表现更稳定，并可解释其优化决策。

**必须有**：held-out plugin compositions、精度约束的 Pareto frontier、compile cost amortization、失败/回退案例；否则只是 Paper A 的增量。

### Paper C（仅 V4 成熟后）：Execution-Graph Co-optimization of Molecular Computation and GPU-Initiated Communication

**主张**：跨计算/通信/插件/执行阶段的共同优化能创造出既有 GROMACS 特定 halo fusion 以外的收益。

**注意**：不保证必然能形成第三篇论文；新颖性需要通过与 2026 GROMACS/NVIDIA 结果实测对比来建立。

---

# PART VII：交付顺序、风险与明确不做什么

## 18. 实施顺序（按依赖和验收门槛，不以日历时间估算）

### Gate 0：可审计的 reference

- [ ] 冻结 V0 力场与数值约定
- [ ] 实现 GPU force + integrator 的 unfused baseline
- [ ] CPU 高精度 reference / OpenMM aligned reference
- [ ] 将每个 step 转换为 dependency graph
- [ ] 编译/运行完整 correctness suite

**达标后才进入** Gate 1。

### Gate 1：第一个可区分的编译收益

- [ ] Source-level operator fusion + compiled CUDA kernel
- [ ] CUDA Graph replay 与普通 launch 作为独立开关
- [ ] 有可重现的 ablation scripts
- [ ] Memory planner + liveness verification
- [ ] 至少一个真正的 CV bias（含梯度）
- [ ] negative control & `do-not-fuse` 策略

### Gate 2：真实 MD 化

- [ ] Neighbor epoch + rebuild/capacity guard
- [ ] Position/velocity constraints
- [ ] PME library region and semantics
- [ ] Regular / rebuild / observe step variants
- [ ] Protein-water / membrane protein benchmarks
- [ ] 长轨迹稳定性与统计验证

### Gate 3：研究级自动编译

- [ ] Plugin manifest/ABI
- [ ] Held-out operator composition benchmark
- [ ] Multi-objective cost model + autotuner
- [ ] Compile amortization & plan cache
- [ ] Explain Plan 与 failure diagnostics
- [ ] 多 λ / bias update 接入

### Gate 4：分布式探索（仅在论文价值明显时）

- [ ] Topology-aware placement + communication dependencies
- [ ] NVSHMEM/MPI backends
- [ ] Cross-GPU graph/communication overlap
- [ ] 与 GROMACS 同等强扩展工作负载对照

## 19. 风险登记

| 风险 | 严重程度 | 应对 |
|---|---|---|
| OpenMM 内部 ABI / buffer ownership 不稳定 | 高 | 最初独立 executor，OpenMM 作为 oracle；adapter 版本钉死 |
| 相同物理模型但不同浮点累积造成比较困难 | 高 | 区分语义一致、数值精度、bitwise reproducibility |
| register spill 导致 fusion 负优化 | 高 | 资源守卫 + measured rejection + unfused fallback |
| Graph capture 与动态图更新不兼容 | 高 | graph families、静态 bounds、update/recapture、opaque fallback |
| 不规则邻居表和约束隐藏越界/收敛风险 | 高 | runtime guards + long-run edge tests |
| 全面支持所有势函数造成范围失控 | 高 | 明确 supported subset，每级单独可交付 |
| Autotuner 数据过拟合 | 中高 | held-out benchmark、跨 GPU validation |
| 小 toy case 很快，真实蛋白没优势 | 高 | W1–W5 真实工作负载与 negative control |
| 自研 FFT / 多 GPU 通信重复现有成熟成果 | 高 | PME opaque library；V4 需独特价值后启动 |
| 编译时间超过长模拟节约时间 | 中高 | amortization-aware policy + compilation cache |

## 20. 明确不做的事

1. V0/V1 **不**重写完整 OpenMM 的所有 forces、constraints、integrators。
2. **不**承诺“整个 timestep 一次 kernel launch”。
3. **不**把 CUDA Graphs、kernel fusion、NVRTC JIT 本身描述为新发明。
4. **不**默认启用 `fast-math`、改变 PME accuracy、替换 constraints 作为无标记优化。
5. **不**拿不同力场/精度下的 ns/day 进行不公平横向排名。
6. **不**为了追求代码量同时开发 CUDA、HIP、SYCL、MLIR 多个 backend。
7. **不**尝试把不透明 Python force 无代价地声明为 GPU-native inlineable。
8. **不**在没有边际科学价值前启动复杂多 GPU 通信重构。

---

# PART VIII：具体第一版实验设计（推荐直接开工）

## 21. Minimal Vertical Slice：一个最小但能发表思想的完整链路

构造一个包含约 1k～10k 个粒子的可控体系：

1. 参考态：harmonic bonds + cutoff LJ + velocity Verlet；
2. CV-1：两原子距离的 harmonic bias；
3. CV-2：局部 contact number 的 smooth bias；
4. CV-3：全局 RMSD 观测（先不施加 bias，作为不可完全融合的对照）；
5. 产生四种配置：no CV、1 CV、2 CV、2 CV + RMSD；
6. 自动产生 Step IR、验证 DAG、生成未融合 kernel；
7. 运行 fusion pass 并解释为什么 RMSD 保留独立归约阶段；
8. CUDA Graph replay；
9. 5 个 ablation 分组（unfused、graph、fusion、graph+fusion、+planner）；
10. 与 reference 逐项验证能量、力、固定步长 NVE、长步数稳定性。

### 21.1 第一阶段算法性任务拆分

**Work package A · IR/Verifier**：能解析状态版本、生成 Graphviz、抓到非法重排。  
**Work package B · CV codegen**：复用坐标 gather，解析 gradient，至少完成 distance + contact。  
**Work package C · Scheduling**：粗粒度 graph 分区、依赖边、独立开关 CUDA Graph。  
**Work package D · Memory**：liveness + stable arena，打印 memory lifetime。  
**Work package E · Evidence**：自动 benchmark、数值比较、报告与可重现环境。

**原则**：第一批任何工作都应让编译器的某一种决定可以被单独检测、测量和否定。

## 22. 预期最有研究价值的实验问题

- **Q1**：同样的 CUDA Graph，在 CV 越来越多时，是否仍留下大规模的中间 global memory traffic？
- **Q2**：局部 CV 与 bias force 联合编译，能否稳定减少每步附加成本，且不是依赖某个手写 CV 特例？
- **Q3**：对于 RMSD/Kabsch 一类全局依赖，成本模型是否能自动选择“局部 fuse + 全局 barrier”的较优方案？
- **Q4**：较多 CV 是否使力累计成为实际瓶颈？在精度和 reproducibility 约束下哪种 reduction 最好？
- **Q5**：添加 PME、constraint、neighbor rebuild 后，V1 的收益是否保留？若消失，具体是哪个阶段吃掉了收益？
- **Q6**：Graph/JIT 的一次性成本需要多少步才能摊销（按实测）？
- **Q7**：在更换 GPU 和 operator composition 后，autotuner 能否比固定经验规则更少犯错误？

---

# PART IX：与现有工作的明确关系（已核对的公开资料）

1. **GROMACS 2023 已引入 CUDA Graphs**，用于 GPU-resident step 减少调度开销；2026 系列仍有相关支持。不能把这一能力当作 KERNELCRAFT 的独占创新。  
   https://manual.gromacs.org/2026.1/user-guide/mdrun-performance.html
2. **NVIDIA / GROMACS（2026-07-09）**详细说明 GPU-initiated NVSHMEM 通信、fine-grained synchronization 和在特定 halo 路径中的 kernel fusion；强调其贡献在通信与依赖感知的 co-design。  
   https://developer.nvidia.com/blog/a-practical-guide-to-gpu-initiated-communication-for-molecular-dynamics-at-scale/
3. **NVIDIA Kernel Fusion（2026-07-10）**明确区分真正的 kernel fusion（共享寄存器/减少 global memory）与 CUDA Graphs 的 launch-scheduling 优化。  
   https://developer.nvidia.com/blog/kernel-fusion-in-nvidia-cuda-optimizing-memory-traffic-and-launch-overhead/
4. **CUDA Programming Guide: CUDA Graphs**包含 graph instantiation、update、node、capture 与依赖规则。  
   https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
5. **OpenMM 8.6 Developer Guide**说明 CUDA 后端的运行时编译/缓存和 fixed-point force accumulation；将两种引擎的原子累计与数值模式直接对齐需要特殊处理。  
   https://docs.openmm.org/latest/developerguide/07_cuda_platform.html
6. **NVRTC / nvJitLink**支持 runtime compilation、linking 与可选 device LTO，适合作为 codegen 的实现工具，而非编译器算法贡献。  
   https://docs.nvidia.com/cuda/archive/12.9.0/nvrtc/index.html  
   https://docs.nvidia.com/cuda/nvjitlink/
7. **NVIDIA CCCL determinism（2026）**说明浮点 reduction 的 `not_guaranteed`、`run_to_run` 和 `gpu_to_gpu` 模式有性能/可重现性 tradeoff；KERNELCRAFT 可以将这种策略显式化，而非默认以最快结果替代严格模式。  
   https://developer.nvidia.com/blog/controlling-floating-point-determinism-in-nvidia-cccl/
8. **OpenMM releases**：2026-09 发布 OpenMM 8.6.1，可作为初始版本钉死的参考 baseline；实际编译集成应记录更细的 commit/build 信息。  
   https://github.com/openmm/openmm/releases

---

## 23. 最终定位与项目成功标准

KERNELCRAFT 的成功不意味着“超越所有 MD 软件”。它至少必须做到：

1. 给定相同物理任务，**有一份可解释、可检查的 MD execution IR**。
2. 对来自不同模块的 GPU CV/局部势组合，**自动生成不同执行计划**。
3. 在多个真实代表性 workload 上，说明 Graphs、fusion、memory planner、autotuner 各自带来的收益、失败与边界。
4. 在正确性、稳定性、内存限制和可重复性约束下选择策略，而非单目标“盲目求快”。
5. 当已有 OpenMM/GROMACS 内核更优时，**能够保留 opaque 调用或者选择 fallback**。
6. 通过扩展机制，使 HamiltonianIR、GPU CV、自由能工作流和未来计算模块可以接入，而不再形成不可维护的手写胶水层。

> **一句话论文定位**：KERNELCRAFT explores *physics-constrained execution-graph compilation for composable molecular dynamics*, where physical semantics define what cannot change, while a GPU compiler automatically optimizes what can.

