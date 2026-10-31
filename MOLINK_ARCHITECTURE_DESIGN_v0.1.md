# MOLINK：面向 OpenMM 的可重链接异构分子计算 Runtime

> **Architecture Design / RFC 0001 — v0.1（2026-10-25）**  
> 状态：**研究设计，尚未实现；所有 CLI、ABI、性能目标均为提案。**  
> 项目暂名：**MOLINK — Molecular Link-Time Runtime & Scheduler**  
> 核心理念：**像 DKMS 管理内核模块一样管理科研算法；像 LTO 链接程序一样重新优化模块之间的调度。**

> **修订（2026-10-29，用户说"加"）：** 模块契约升级到 v0.2，全文见 `docs/CONTRACT_v0.2.md`（下文 §5.2）。
> v0.2 新增三种模块种类（同一步的力 / 段边界参数更新 / 迟到分析）、时序、进程、GPU 资源、适配器、生命周期、启动字段；v0.1 manifest 照旧有效。
> 背景（用户 2026-10-27）：项目目标是"我们的runtime 要把他们沾到一起 别让我开发麻烦死"，见项目 `CLAUDE.md`。
>
> **修订（2026-10-29，用户说"加在一起MOLINKForce  因为未来 捏到一起"）：** 并入 openmm_kokkos，见下文 §8.1 与 `docs/MERGE_KOKKOS_PLAN.md`。OpenMM 插件名定为 `MOLINKForce`。本文其余章节未改。

---

## 0. 一页摘要

### 0.1 问题是什么

科研人员开发一个新的 Tool S、MLP、CV、Bias、QM 修正项，离线能算，却经常难以变成高效的 *online/on-the-fly* 分子模拟模块。

原因不止是接口：**模块各自携带一套并不面向全局优化的局部调度与运行时**。例如 OpenMM 有计算调度与设备内存，Torch 又有自己的算子图、执行器、分配器和自动微分；当 OpenMM 以一次 `execute()`/回调的形式调用 Torch，外层无法观察并重排 MLP 内部邻居表、前向、反向和力写回的真实依赖，跨框架的复制、同步、布局变换可能破坏吞吐。

### 0.2 要造什么

**不是重造 OpenMM，不是另一个 MiMiC，不是一个更大的插件仓库，也不是把所有程序硬编译成一个 CUDA kernel。**

MOLINK 是架在 OpenMM 现有核心与计算后端之间的 **模块 ABI + 任务/调度 IR + 异构链接器 + 轻量 Runtime**：

1. 模块带来**计算**、**资源/物理语义**、**可选择的局部执行方案**，而非只提供不可见的 `execute()`。
2. 全局链接器可**采纳、修改、拆解或替换**模块的局部调度，生成一个满足依赖的 **whole-workload execution plan**。
3. 以 OpenMM 为首个物理核心，保留成熟积分器、PME、约束、力场及插件 API；第一阶段不重写全部 MD 引擎。
4. 使用 AOT/profile-guided specialization，将可编译的 MLP/算法降低为尽可能**不依赖 Python/LibTorch**的原生算子；不能降低的程序保留为黑盒异步适配器。
5. 提供少量通用预编译 Runtime；只在安装新模块、模型/硬件/体系配置改变时对相关部分重编译和重新链接，缓存产物。

### 0.3 可证伪的创新假说

> 对相同物理计算、相同 GPU、相同精度，**将模块内部调度作为可重新链接的程序输入**，再做跨模块的内存驻留、任务放置与依赖约束优化，能够比“多个独立调度器 + 轻量插件胶水”的组合降低关键路径时间；并显著降低新算法进入在线模拟的工程成本。

这仍是**待验证的研究假说**，不是已经证明的学术首创。重点必须实证地区分：去 Torch 的收益、模块内部算子重编译的收益、全局调度的增量收益。

---

## 1. 需求与边界

### 1.1 必须做到（MUST）

- **OpenMM-first**：第一后端复用 OpenMM `System`、`Context`、`Integrator`、`Force` 的既有语义。
- **DKMS-like module lifecycle**：发现、构建、验证、安装、更新、失效、增量重编译、缓存、卸载。
- **模块自带可表达的调度方案**：每个模块提供任务 DAG、运行期资源与多版本实现；必要时保留 opaque fallback。
- **Global scheduling authority**：模块提交*候选*执行计划；最终设备放置、stream、依赖事件、缓冲区生命周期由全局链接器/Runtime 负责。
- **Online correctness**：支持当前 MD 步所需的同一步力计算；不能为了异步执行使用未来坐标、上一时刻力或破坏物理采样而不标注。
- **轻量运行**：编译期可以使用 Torch/JAX/Python，原生执行目标不要求它们在进程内加载；以依赖清单和实际动态链接检查为准。
- **退化兼容**：无法降低的模块可以作为黑盒，性能不保证提升但不能被拒之门外。
- **可测性**：GPU timeline、CPU task timeline、同步、复制、critical path、能量/力误差、启动成本，必须可追踪。

### 1.2 明确暂不做（NON-GOALS）

- 完全兼容任意 Python 程序并自动变成 `.so`（不可现实保证）。
- 首版重新实现 PME/FFT/SETTLE/SHAKE/所有 OpenMM Integrator。
- 绕过当前步力计算的真实因果依赖、未经验证地替代 MD 为生成模型。
- 把 CPU 计算一律当作 GPU 的补充，或强行把所有算子融合到单 kernel。
- 运行时篡改 PBS 资源授予、跨用户抢占 GPU、自动投递/终止作业。
- 允许改变势能函数、积分/采样分布而不经过明确的近似策略和独立验证。

### 1.3 成功定义

**价值公式不是“模块数量”而是：**

```
new scientific algorithm
  + declarative compute/scheduling contract
  + target OpenMM workload
  + target CPU/GPU resources
      -> verified native module
      -> whole-workload relink
      -> reproducible online simulation
```

---

## 2. 为什么现有框架不足以直接满足这个目标

| 软件/机制 | 已经解决 | MOLINK 拟解决的剩余问题 |
|---|---|---|
| OpenMM Core / Plugin / KernelFactory | 扩展 Force、Platform、底层 kernel 与编译缓存 | 外部模块和内置算子之间**全局可见的细粒度调度语义**；不能只靠原有 `ForceImpl::execute()` |
| OpenMM-Torch | 在线调用 PyTorch 模型；具备 GPU 连接路径与 CUDA Graph 支持 | 将 Torch 的 MLP 内部任务、梯度与内存生命周期从黑盒中释放出来；消除多余同步/布局转换 |
| MiMiC / MDI | 多程序耦合与 QM/MM 数据交换 | **透明算子**跨引擎重排、调度重链接；黑盒任务仍可沿用松耦合 |
| Kokkos / SYCL / CUDA Streams | 可移植执行/异步构造 | 分子计算中的**物理求值时序**、force accumulation、约束、随机数、邻居列表规则 |
| MLIR / IREE / AOTInductor | 通用中间表示、模型编译、图优化 | 物理算子元数据、模块安装/重链接、OpenMM 状态所有权与 CPU/GPU 联合关键路径优化 |

**源码证据（截至 2026-10）：**

- OpenMM 低级 API 的 `KernelImpl` / `KernelFactory` / `Platform` 分层是既有机制：<https://docs.openmm.org/latest/userguide/library/01_introduction.html>。
- OpenMM 允许外部库式 `CustomCPPForceImpl`，其典型模型是传递坐标与返回力：<https://docs.openmm.org/latest/developerguide/09_customcppforceimpl.html>。
- `openmm-torch` README 中 `TorchForce` 已被标记 deprecated，推荐 `PythonTorchForce`；**不能用旧版本的性能缺陷概括整个插件**：<https://github.com/openmm/openmm-torch/blob/master/README.md>。
- **旧 `TorchForce` CUDA 路径**的 `CudaTorchKernels.cpp` 有 `cuCtxSynchronize()` 和 `energyTensor.item<double>()`，后者触发主机读取同步；`PythonTorchForce` 有不同的 `getPositions()` / `compute()` / `addForces()` 路径：<https://github.com/openmm/openmm-torch/blob/master/platforms/cuda/src/CudaTorchKernels.cpp>、<https://github.com/openmm/openmm-torch/blob/master/platforms/common/src/CommonTorchKernels.cpp>。
- AOTInductor 可部署到 C++，但**无 Python 不意味着无 LibTorch**，需要核对其实际 C++ loader 的依赖：<https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html>。

以上说明**存在工程切入点**；不证明已独占研究空白。

---

## 3. 架构总览

```text
                     BUILD / LINK TIME（允许很重）

  OpenMM System   Tool S        MACE/NequIP       QM/ML utility
        |           |               |                  |
        |     Module Contract   Torch/JAX/Native    Opaque API
        |           |               |                  |
        +-----------+-------+-------+------------------+
                            |
                    Module Resolver
                            |
           +----------------+----------------+
           |                                 |
   Compute / Physics IR                 Scheduling IR
   - typed buffers                     - task DAG
   - force/energy meaning              - placement variants
   - dependency, purity                 - latency/cost hints
   - update frequencies                - sync/resource hints
           |                                 |
           +----------------+----------------+
                            |
           Global Heterogeneous Linker / Profiler
        - legality checks / critical-path analysis
        - reuse/fuse buffers & computation when valid
        - CPU/GPU placement, event graph, stream plan
        - incremental rebuild / compile cache
                            |
           +----------------+----------------+
           |                                 |
       native GPU/CPU                legacy opaque adapter
       kernels / graphs              (fallback, no fusion)
           +----------------+----------------+
                            |
                      Runtime Bundle

                     EXECUTION TIME（尽量很轻）

             OpenMM Core + MOLINK Runtime Shim
               | positions / box / params |
               |   device-resident state  |
               +------------+-------------+
                            |
            Verified execution plan + event DAG
              CPU pool     CUDA Graph/Streams
                     \      /
                   Force reduction
                            |
                   OpenMM integration
```

**不允许假装 OpenMM 目前已提供全部所需 hook**：仅有标准 Force 插件时，能接入并优化我们自己模块的内部任务；要把 *OpenMM 内置 MM/PME kernel* 与 S 的任务图全局联合编排，需要更深层次的 CUDA Platform / Context / force-scheduling 扩展或实验性 fork。

---

## 4. 核心架构原则

### 4.1 模块“带调度”，但不带最终调度权

一个模块不是一个静态 `execute()` 黑盒，而是提供：

- **What**：输出能量、力、virial、参数导数或任意受控状态；输入哪些 buffer。
- **When**：在积分哪一阶段求值、每几步更新、是否依赖先前状态。
- **Where**：可用 CPU SIMD / CUDA / 其他后端；所需内存和拓扑条件。
- **How candidates**：可选 `neighbor_gpu`、`neighbor_cpu`、`fused_e3nn`、`unfused` 等局部版本。
- **What may change**：可融合、可重排、可合并 buffer、动态形状/邻居表失效条件。
- **What must not change**：严格依赖、输出定义、精度与随机性约束。

全局链接器可以对合法区域重新排序、选择版本、划分 stream、共享内存、进行 codegen；非法区域保持原顺序。

### 4.2 层次区分

| 层 | 唯一主要职责 |
|---|---|
| Module Packaging | 版本、兼容性、依赖、安装/更新、manifest |
| Compute IR | 计算语义、tensor/buffer、力与能量、更新时序 |
| Scheduling IR | DAG、候选算法、设备限制、生命周期、成本测量点 |
| Heterogeneous Linker | 合法性分析、全局重排、数据驻留、融合、任务放置 |
| Codegen/AOT | 生成 C++/CUDA kernels、launch code、native weights |
| Micro Runtime | 加载模块、复用设备 context、执行 DAG、管理事件与异常 |
| OpenMM Adapter | 保持 System/Context/Integrator 接口和力学状态一致 |

### 4.3 三类模块，避免无法兑现的“万能编译”

1. **Opaque**：仅有 `enqueue()` / `wait()` / 外部 API；无法进入算子级优化，只能做外部调度与数据交接。
2. **Schedulable**：提供内部 DAG、设备 variants、buffer 生命周期；全局可重排但不能重写具体 kernel。
3. **Compilable**：提供细粒度 Compute IR、必要的能量-力导数规则；允许跨模块 fusion / codegen。

Opaque 是兼容性保障；Schedulable 是第一阶段目标；Compilable 是长期创新重点。

---

## 5. Module Contract v0（示例，不是已发布接口）

```yaml
abi_version: "0.1"
name: tool_s
version: "0.1.0"
kind: force_provider

physics:
  result: [energy, forces]
  force_semantics: conservative_gradient  # 或 explicit_force
  evaluation_stage: force_evaluation
  time_policy: same_step                 # 禁止偷换成上一帧
  update_interval_steps: 1
  precision_policy: mixed_with_validation
  energy_units: kJ/mol
  force_units: kJ/mol/nm
  position_units: nm
  rng: none

buffers:
  positions: {owner: openmm, access: read, location: device}
  box: {owner: openmm, access: read, location: device}
  neighbors: {owner: runtime, access: read, invalidates_on: neighbor_rebuild}
  forces_s: {owner: module, access: write, location: device}
  energy_s: {owner: module, access: write, location: device}

stages:
  - {id: preprocess, outputs: [descriptors]}
  - {id: evaluate, needs: [preprocess], outputs: [energy_s]}
  - {id: forces, needs: [evaluate], outputs: [forces_s]}

variants:
  - id: native_cuda
    device: cuda
    source: tool_s.compute_ir
    supports_graph_capture: true
  - id: cpu_vectorized
    device: cpu
    source: tool_s_cpu.so
    transfer_requirements: [descriptors]
  - id: legacy
    device: external
    source: tool_s_original.so

scheduling:
  allow_global_reschedule: true
  allow_buffer_aliasing: false
  allow_cross_module_fusion: true
  required_sync: []
  static_shapes: false
  exported_cost_probes: [preprocess, evaluate, forces]

compatibility:
  openmm_min: "8.x"   # 占位：发布时固定实际范围
  backend: [cuda]
  compute_capability: [sm_89, sm_120] # 占位：以实际构建矩阵为准
```

**特别说明：** `energy_s`、`forces_s` 必须指明是否导出的是 $-\nabla E$、直接预测力或多个不完全保守的修正力；对于纯能量模型，force backward 必须纳入编译图，不能把 autodiff 责任偷偷退回 Torch。

### 5.1 必须可验证的副作用合同

Module ABI 还必须描述：

- 读/写集合、原子顺序是否与 OpenMM 重排后的索引一致。
- 周期边界、盒矩阵与最小镜像语义。
- neighbor list cutoff、skin、重建触发条件。
- 是否进行设备端原子力累加、是否写入共享 force buffer。
- 是否含全局归约、MPI collective、SCF 内循环、显式 host callback。
- 动态内存分配、动态原子数、条件分支、异常传播机制。
- 参数/权重更新时是否失效 CUDA Graph 和已编译调度。
- module/thread/process 安全性及决定性（deterministic）声明。

缺这些信息时，必须退回 opaque mode，不能“猜测”安全可重排。

### 5.2 Module Contract v0.2（2026-10-29 并入）

全文：`docs/CONTRACT_v0.2.md`。要点：

- `kind`：`force_provider`（同一步的力）、`periodic_update`（段边界提交参数，如 openmm-ES）、`observer`（只读、可迟到，如 JAXPBSA online）。
- `timing`：`same_step` / `segment_boundary`（strict 或 async_lagged）/ `lagged`；非 same_step 的结果一律在输出中标注，落实 §1.1 "不能……而不标注"。
- `process`、`resources`、`adapter`、`lifecycle`、`startup`：进程模型、GPU 共享、框架适配器（框架类型只出现在适配器层）、checkpoint 与续跑、常驻进程与环境搬运。
- 本节 §5 的 v0.1 契约仍有效，等价于 v0.2 中 `force_provider` + `same_step` + `in_process` + `native_c_abi`。

---

## 6. Scheduling IR：项目真正的核心

### 6.1 不能保留两个嵌套 Scheduler

传统结构：

```text
OpenMM step scheduler
    └── TorchForce execute()
          └── Torch dispatcher
                ├── neighbor/search
                ├── descriptor / equivariant layers
                ├── autodiff / backward
                └── copy/reduction
    └── force aggregation / integrate
```

目标结构：

```text
                     Global DAG
     +-----------+---------+---------+--------------+
     |           |         |         |              |
  MM local     PME      S-neighbor S-forward     CV inputs
     |           |         |         |              |
     |           |         +-------> S-backward      |
     +-----------+-------------------+--------------+
                             |
                         Force merge
                             |
                          Integrate
```

这里没有把依赖图画成“所有节点都可并行”。每一条真依赖仍必须满足。上图只展示模块边界不再人为阻断不相关工作。

### 6.2 节点和边的 IR 定义（建议）

```text
Task {
  id, kind, input_buffers, output_buffers,
  device_variants[], launch_constraints,
  side_effects, state_version, profiling_id,
  cost_model, is_capturable, code_reference
}

Edge {
  src, dst, type: RAW|WAR|WAW|EVENT|PHYSICAL|COLLECTIVE,
  state_epoch, required_memory_visibility
}

Buffer {
  dtype, shape, stride, owner, memory_space,
  lifetime, version, alias_policy, transfer_cost
}
```

`PHYSICAL` 依赖包括积分所需同一步力、约束施加次序、thermostat RNG 使用时机与热力学状态变更；不能只用 tensor 读写关系推导。

### 6.3 编译优化顺序（保守设计）

1. **Legality pass**：检查 buffer 版本、积分物理、side effects、原子序、PBC、精度、数据竞争。
2. **Liveness / Residency pass**：共享位置/盒缓存/邻居表；尽量避免 host 往返与跨框架复制。
3. **Variant selection**：按体系规模、硬件、兼容性和实测延迟选择 CPU/GPU 实现。
4. **Graph partitioning**：opaque 与 transparent 边界、CPU/GPU transfer 节点、可捕获 CUDA Graph 子图。
5. **Fusion**：只对能减少总成本且不破坏正确性的算子融合；考虑 register pressure、occupancy、launch overhead。
6. **Overlap / Event placement**：显式等待事件而不是默认整个设备同步；必要时同步。
7. **Profiling-guided relink**：短时校准后重选执行计划；不允许在生产步内无限尝试探索。
8. **Verification**：将最终图与合法性证明/数值测试结果一起缓存。

### 6.4 调度优化目标

最小化**MD step 关键路径和全运行成本**，而非最大化利用率：

\[
\min_{P \in \mathcal L} \Big[T_{\mathrm{startup}}(P)+N_{\mathrm{steps}}\cdot\mathbb E[T_{\mathrm{step}}(P)]+T_{\mathrm{maintenance}}(P)\Big]
\]

其中 \(\mathcal L\) 为所有满足物理及资源约束的合法执行计划；\(T_{\mathrm{step}}\) 必须根据依赖、CPU/GPU 并行度、传输重叠和争用计算，而不是把 kernel 耗时机械相加。

**收益分摊**：

\[
N_{\mathrm{break-even}} =
\frac{T_{\mathrm{compile}} + T_{\mathrm{profile}}}
{t_{\mathrm{default}} - t_{\mathrm{specialized}}}
\]

当 \(t_{\mathrm{specialized}}\ge t_{\mathrm{default}}\) 时不该编译专属版本。

### 6.5 CPU/GPU 异构的关键反例

- 不要因为 bonded kernel 很小就强行放到 CPU：坐标已经 GPU-resident 时，往返复制可能更贵。
- GPU 向 CPU 只传精简 descriptor 可能比传整个坐标系有利，但必须 profile。
- CPU 预处理与 GPU MLP 可能存在硬依赖，不能为“并发”而虚构并行性。
- 为将模型放到 GPU 开多个 stream 不等于吞吐上升；register、SM、内存带宽争用可能拖慢。
- PME FFT/全局 reduction/SCF 收敛等存在真实的全局依赖。
- CUDA Graph 捕获失败、邻居表重建、动态形状等必须有显式 fallback。

---

## 7. Torch 去框架化：Build 重，Run 轻

### 7.1 生命周期

```text
Training / Research: Torch / JAX / e3nn
                    |
          export model + weights
                    |
     capture graph / lower operators
                    |
    generate forward + force backward
                    |
   device kernels / CPU variants / buffers
                    |
       native self-contained module
                    |
         MOLINK linker + Runtime
```

**术语严格区分：**

- *No Python runtime*：进程没有 Python 解释器，不代表无 LibTorch。
- *No LibTorch runtime*：必须实测动态链接依赖、打包产物以及启动时共享库加载；不能仅凭“编译成 `.so`”宣布成功。
- *No framework dispatch in hot path*：没有 Torch eager dispatcher、Tensor wrapper 和 per-step autograd dispatcher；native force VJP/backward 已包含在 codegen 中。

### 7.2 MLP 的模块化拆分

```text
positions / box
      |
neighbor list (可考虑共享，但格式/语义需兼容)
      |
radial / angular features
      |
equivariant message passing / tensor product
      |
energy reduction
      |
compiled VJP / backward
      |
force buffer (GPU resident)
      |
common force reduction
```

对于 MACE/NequIP/DPA 一类复杂模型，可按阶段推进：

- 小型定形网络：纯 native kernel 验证从 Torch 脱离。
- 导出可读计算图及梯度图；无法识别的操作降级 opaque。
- 等变 tensor product、scatter/reduce、neighbor rebuild 逐步 native lowering。
- 处理动态图结构、cutoff 平滑性、FP32/FP64 精度与力误差。
- 除了 forward wall time，还报告 **energy + force** 完整执行成本。

### 7.3 内存所有权

- OpenMM 初期仍拥有坐标、速度、盒与主要 force buffer；MOLINK 不得擅自长期占有不稳定 device pointer。
- 若 OpenMM 会原子重排，必须使用映射或受支持的导出 view；避免未经声明的 pointer alias。
- 让模块共享已约定的 CUDA stream/event/memory-pool；不允许任意隐式全局同步。
- 模型权重一次加载、长驻显存（在容量允许时）；同模型多调用复用而非重复初始化。
- 所有 buffer 生命周期显式声明，以便全局复用而不覆盖尚未消费的数据。

---

## 8. OpenMM 集成策略：不要假装修改一行插件就能接管所有调度

### Tier 0 — 标准插件，无 core fork

- `MOLINKForce` 暴露一个或多个模块，为 OpenMM 提供在线计算。
- MOLINK 可优化**自己模块内部**的调度；对 OpenMM 内置 MM/PME 仍视为部分不透明。
- 可以先证明去框架化、GPU buffer 接口、CUDA events、模块打包与稳定运行。
- **无法宣称完全的 MM/MLP 跨模块融合或全局重排。**

### 8.1 Tier 0 的设备层：并入 openmm_kokkos（2026-10-29）

全文：`docs/MERGE_KOKKOS_PLAN.md`。合并后的正式代码：`projects/openmm-kokkos/`（从 M2 起在此开发，原项目冻结、不删；见 `projects/README.md`）。

- **分工**：openmm_kokkos 提供"怎么接进 OpenMM 的设备层"（零拷贝读 `posq` / `atomIndex`、2^32 定点 SoA 写力缓冲、能量缓冲、reorder、force group、checkpoint、标准插件布局）；MOLINK 提供"模块怎么声明、怎么排"（契约、`abi.h`、IR / legality / scheduler）。
- **插件**：`KokkosForce` 插件栈推广为 `MOLINKForce`，下挂多个后端（Kokkos 算子、`abi.h` native 模块，将来的编译型 JAX）。
- **已实测的设备层事实**（kasuga01 2080 Ti，OpenMM 8.5.2.dev，`openmm_kokkos/results/P0-3`、`P1-4`）：Kokkos 每次 launch 都把当前 context 换成 primary context，OpenMM 用自建 context，两者之间每次力评估 GPU 空等约 216 µs；primary-context shim（`LD_PRELOAD`）可消除这部分，但会让同卡所有 OpenMM / Kokkos / Torch / JAX 共用一个 context。PythonForce 每步额外 1–5 ms，且工作线程路径偶发 NaN。
- 这条事实回答了本文 §3 末尾"不允许假装 OpenMM 目前已提供全部所需 hook"的一部分：Tier 0 插件能零拷贝接设备 buffer，但 context 统一要靠 shim 或 Tier 1 级别的 OpenMM 改动（ADR-003）。

### Tier 1 — OpenMM CUDA backend 的受控增强（优先研究里程碑）

- 引入可选 `SchedulableForce` / `ExecutionGraphProvider`（新内部接口，仅为提案）。
- 暴露安全的 buffer views、force staging buffers、任务注册/执行图 hook。
- 在 force evaluation 边界合并模块任务；未转换的 ForceImpl 作为 opaque node。
- 原有 API 和传统执行路径维持功能不变。
- 如需改动 OpenMM 内部接口，必须在独立实验分支完成 ABI/版本矩阵测试。

### Tier 2 — Native Hybrid Backend

- 在保持 OpenMM 物理接口的同时，接管更多力核与积分阶段的执行计划。
- 编译器可分析 bonded / real-space / MLP / CV / PME 的任务，决定如何 partition、overlap、fuse。
- 仅在 Tier 1 的分步 profiling 证明确有增量收益时实施。

**不建议**一开始另写完整的 CUDA MM 引擎。那会吞掉五亿 tokens，却不直接验证核心假说。

---

## 9. DKMS 式构建与发布

### 9.1 首批运行模式

| 运行模式 | 适用对象 | 编译策略 |
|---|---|---|
| `compat` | 老插件、未知算法 | 保守 opaque adapter、最小调度侵入 |
| `native` | 常见 MM + 已支持 MLP | 预编译 runtime + 选择模块 variants |
| `hybrid` | ML/MM + CV/Bias + CPU/GPU 混用 | 预编译模板 + profiling-based relink |
| `specialized` | 长轨迹、固定拓扑和 GPU | 针对具体 workload 生成/缓存优化执行图 |

默认模式不应要求安装 CUDA compiler 或模型训练环境。

### 9.2 拟议 CLI（尚不存在）

```bash
molink module inspect ./tool_s
molink module install ./tool_s --validate
molink build --system system.xml --modules tool_s,mace --profile hybrid
molink benchmark --system system.xml --compare openmm,openmm-torch,native,linked
molink run --bundle ./build/system.molink --steps 5000000
molink cache list
molink cache invalidate --module tool_s
```

### 9.3 缓存键

最少包含：

- Compute/Schedule IR 版本与 compiler commit。
- Module ABI/版本/权重校验和、Force 参数、拓扑/布局特征。
- GPU 架构、驱动兼容范围、CUDA toolkit、math library ABI。
- 精度模式、PBC、neighbor list policy、integrator/force schedule。
- 编译优化开关与 legality pass 版本。

动态坐标、随机数状态与当前速度不是编译缓存键。通常的 λ、温度、Bias 参数若声明为运行期动态参数，亦不应导致每步重编译。

### 9.4 模块产物

```text
runtime-bundles/<hash>/
├── manifest.json
├── execution_plan.bin
├── proof_and_validation.json
├── libmolink_module_tool_s.so
├── weights.tool_s.bin
├── kernels/
│   ├── sm_89.cubin
│   └── sm_120.cubin
├── profile.json
└── dependency_lock.json
```

`sm_120` 等只是示例产物名，须以 CUDA 实际可用架构和编译参数为准。优先把缓存和编译临时目录放在节点本地存储，减少集群共享 NFS 的 metadata 压力。

---

## 10. 从离线 Tool S 到在线力场的端到端案例

**输入**：Tool S 有 CPU descriptor 构造、GPU 的神经网络修正、最终 \(E_S(\mathbf R)\) 与 \(\mathbf F_S=-\nabla E_S\)。原始程序只支持读文件做 offline evaluation。

### 10.1 Legacy 路径

```text
positions from MD
 -> serialize/copy/adapter
 -> Tool S own runtime
 -> CPU descriptor
 -> GPU network and backward
 -> return/copy forces
 -> OpenMM force merge
 -> integrate
```

### 10.2 Schedulable 路径

```text
positions (OpenMM owned)
  | \
  |  +-> MM / PME independent work ----+
  +-> minimal CPU descriptors           |
            |                           |
         asynchronous transfer          |
            |                           |
         S native GPU kernel + VJP      |
            |                           |
            +---------force buffer------+
                        |
                  force reduction
                        |
                      integrate
```

编译器选择是否把 `descriptors` 放 CPU，不是固定必须用 CPU。如果传输使整条关键路径更慢，则全部在 GPU 执行。

### 10.3 遇到无法在线的 S 怎么办

| S 的性质 | 推荐方案 |
|---|---|
| 输入输出纯函数、张量算子有定义 | 降低成 Compilable IR |
| 内部 CPU/GPU 算子有依赖图 | 导出 Schedulable IR |
| 原生 C++/Fortran / MPI 黑盒 | Opaque adapter，异步调用但保留真实同步 |
| 依赖不可预测的全局优化或外部数据 | 先支持指定时点触发；不许宣称每步 online |
| 每步必须长时间 SCF 或重求邻居 | 使用正确的成本模型，不承诺 GPU 自动消除硬依赖 |

**关键现实边界**：将一个 offline 算法转成 online force 还要求其对每个采样构型输出可用的能量与力、具有稳定性及合理的梯度/物理定义。调度器只能解决执行架构，不能把不合适的物理方法自动变成正确的势函数。

---

## 11. 验证：分离每种优化的真实贡献

### 11.1 最关键的消融矩阵

| 代号 | 运行方案 | 解释哪种收益 |
|---|---|---|
| A | OpenMM + 原生 OpenMM-Torch（固定版本） | 现实基线 |
| B | OpenMM + Torch 使用自身 CUDA Graphs | 排除现成 Graphs 收益 |
| C | OpenMM + Native Tool S / Native MLP（同样的模块边界） | **框架去除**、原生算子的收益 |
| D | OpenMM + 同样 Native 模块但导出内部 DAG | **模块内部重调度**收益 |
| E | MOLINK 全局链接：MM + S（必要时 enhanced backend） | **跨模块调度**的增量收益 |

**E 必须与 D 比，而不能只与 A 比。** 否则单纯“去 Torch”得到的加速会被错误宣传为全局调度创新。

### 11.2 工作负载矩阵

- 小体系（~1k 原子）：测试 launch/sync/CPU 框架开销。
- 中体系（~10k–30k 原子）：测试 GPU-resident 与 CPU/GPU overlap。
- 大体系（~100k 原子）：测试 memory bandwidth、neighbor rebuild、PME 主导的瓶颈。
- 纯 MM、MM+CV/Bias、MM+小 MLP、MM+大 MLP、MM+黑盒 QM 修正，至少每类有明确适用基线。
- GPU：以实验室已有不同世代卡验证移植性；例如 3090、4090（每种硬件单独 profile）。

### 11.3 性能必须报告

1. Total startup-to-result wall time；分解 import/load/compilation/profiling/warmup/production。
2. Steady-state step latency、ns/day、每步调用数、关键路径。
3. Host sync 次数、CPU/GPU timeline、H2D/D2H/D2D 量、device idle time。
4. Kernel launch/Graph replay 次数、寄存器压力/occupancy（可获取时）、显存峰值。
5. 相同体系/模型下能量+力完整计算吞吐；不是只测网络 forward。
6. 每新增一类 Tool S 所需手工 glue 代码量及移植时间（工程生产率指标）。

### 11.4 物理正确性门槛

- 单帧 \(\Delta E\)、每原子 \(\|\Delta F_i\|\)、最大与 RMS force errors。
- PBC 包装、atom reordering、force accumulation、neighbor rebuild 一致性。
- 确定性同配置下短程 trajectory 差异与误差来源；不要求不同浮点归约顺序逐位一致。
- NVE 漂移、Langevin/NVT 平衡分布、约束误差、长程相关性；测试协议分层制定。
- ML/MM 混合时明确势能与力的保守性、重复计算/双计数问题。
- 对近似异步/多时间步算法另设物理验证，不允许混入完全等价执行路径。

### 11.5 Go / No-go 关卡（研发门槛，不是速度承诺）

| Gate | 要求 | 不通过怎么办 |
|---|---|---|
| G0 | 在源码/Profiler 中确认可消除的重复同步或拷贝 | 改为针对更合适的负载，或放弃此瓶颈 |
| G1 | Tool S 能通过 ABI 进行在线能量/力计算、物理测试通过 | 不继续做编译器 |
| G2 | Native MLP 实现完整 forward+force，且准确性通过 | 退化为 Schedulable/opaque，不宣称无 Torch |
| G3 | **D 优于 C**：模块内部 Schedule IR 有可测价值 | 缩小调度层范围 |
| G4 | **E 优于 D**：跨模块调度显著减少关键路径（研发目标：选定混合负载 ≥20%） | 不做大规模全局编译器 |
| G5 | 加上编译开销后，长轨迹能正向摊销 | 改进 cache/preset，仅对适合负载启用专属编译 |

---

## 12. 分阶段施工计划（五亿 tokens 不得用在无效大重构）

### Phase 0 — 调度边界侦察

- 对照 OpenMM CUDA ForceImpl / CommonCompute / `openmm-torch`，标出真实同步、数据复制与 launch 路径。
- 使用 Nsight Systems/CUDA events 做 1k/10k/100k 体系时间线。
- 实现最简单的性能追踪标签，发布 baseline 报告。

**交付：** `docs/BASELINE_AUDIT.md`、可复现实验脚本、主要瓶颈排行榜。

### Phase 1 — SDK + DKMS 模块生命周期

- Manifest schema、ABI、模型/算子注册、CPU/GPU buffer 契约。
- `molink module install/build/inspect`，本地缓存、版本失效。
- Tool S 的 opaque 和 native 两种实现，在 OpenMM 标准插件路径上在线计算。

**交付：** `tool_s` 示例、契约验证器、无核心修改的 MVP。

### Phase 2 — Scheduling IR + Module-local linker

- 导出 Task DAG、设备 variant、内存读写、关键路径。
- 选择一个小型 MLP，导出**完整 energy+force** 原生实现。
- 在 `Torch -> Native` 与 `Native -> Rescheduled Native` 之间做严格消融。

**交付：** `scheduler-ir/`、编译器原型、B/C/D 对照报告。

### Phase 3 — OpenMM enhanced scheduling backend

- 实验性修改 OpenMM 后端以暴露安全的内置任务边界。
- Opaque Force 兼容、可重排 Force 注册、force accumulation 合同。
- 全局 buffer ownership、CUDA event DAG、CPU pool 与设备放置算法。

**交付：** 同等物理配置的 D/E 性能报告、后端补丁、测试矩阵。

### Phase 4 — Specialized linking + Profiles

- 性能代价模型、profile-guided variant selection、缓存与增量 relink。
- `compat/native/hybrid/specialized` presets。
- 环境升级后自动验证、失效与回滚。

**交付：** runtime bundles、bench reproducibility pack、开发者手册。

### Phase 5 — 泛化（取决于 Phase 3–4 是否通过）

- 更多等变 MLP、CV/Bias、MTS、黑盒 QM/MM 适配。
- 非 OpenMM 引擎的前端 adapter，保持同一 IR 和模块包。
- 论文重点：可重链接调度语义、量化消融、端到端在线化的生产率收益。

---

## 13. 代码仓库建议

```text
MOLINK/
├── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── BASELINE_AUDIT.md
│   ├── MODULE_ABI.md
│   ├── SCHEDULING_IR.md
│   ├── PHYSICS_CONTRACT.md
│   └── PERFORMANCE_PROTOCOL.md
├── schemas/
│   ├── module-manifest.schema.json
│   └── schedule-ir.schema.json
├── sdk/
│   ├── include/molink/abi.h
│   └── examples/tool_s/
├── compiler/
│   ├── frontend/
│   ├── legality/
│   ├── partition/
│   ├── fusion/
│   └── codegen/
├── runtime/
│   ├── core/
│   ├── cuda/
│   └── cpu/
├── adapters/
│   ├── openmm_plugin/
│   ├── openmm_enhanced/  # 实验性补丁，非默认依赖
│   └── legacy/
├── ml/
│   ├── export/
│   └── native_ops/
├── tests/
│   ├── abi/
│   ├── physics/
│   ├── compiler/
│   └── integration/
└── benchmarks/
    ├── scripts/
    ├── workloads/
    └── reports/
```

### 建议第一个 PR

**不要先写一个庞大的编译器。** 第一个 PR 只做：

1. 一个 native CUDA 的 `ToolSForce`，在同一步接收 OpenMM 坐标、回传能量和力。
2. 一个 instrumented adapter 记录 H2D/D2H、同步和 kernel timeline。
3. 一个 `Module Contract` manifest，以及合法性检查器的最小实现。
4. 一个 CUDA-only 的旧插件 vs native adapter 性能/力误差测试。

第一个 PR 成功以后，才开始 Schedule IR；否则会先写出一堆没有真实瓶颈依据的抽象层。

---

## 14. 风险清单

| 风险 | 防范措施 |
|---|---|
| “压缩”只减少依赖而不提升热路径速度 | 先测启动与稳态各自瓶颈，分别报告 |
| 把旧 TorchForce 的同步误认作新 PythonTorchForce 问题 | 对每个精确版本和执行模式取 timeline |
| 原有 OpenMM 插件无法跨 Force 实现完全全局调度 | Tier 0/1 分开，必要时增强 CUDA backend |
| 原生 MLP 不支持等变梯度/动态邻居表 | 支持不完整则 opaque fallback，不假装已优化 |
| Shared neighbor list 与模型的 cutoff/edge features 不兼容 | 显式协议，不能直接强行共用 |
| Kernel fusion 降低 occupancy、产生更多 register spills | 代价模型 + 可回退的 variant |
| CPU/GPU 异构传输比省下的 GPU 时间更昂贵 | Profile-guided placement，GPU-only 是合法选择 |
| 整体执行计划运行中失效 | 版本化状态 + invalidation + 非捕获回退路径 |
| 能量标量从 GPU `.item()` 造成无意义同步 | 延迟 energy host read；仅请求时获取；真实约束下可同步 |
| 调度改变积分语义或随机数流 | Legality checker + physics regression gate |
| 嵌入任意第三方代码的 ABI、安全与供应链风险 | 隔离 build、签名/校验和、依赖锁定、最小权限，可信模块白名单 |
| 维护庞大的 OpenMM fork | 尽量上游化、独立 patch、严控内核侵入范围 |

---

## 15. 论文叙事（必须有结果才能写）

**不成立的标题：** “A Fast Heterogeneous CPU-GPU Molecular Dynamics Engine”——覆盖过多既有工作。

**有潜力的方向：**

> *Relinkable Scheduling Contracts for Online Integration of Heterogeneous Molecular Computation Modules*

对应的实验问题：

- 原有系统有哪些人为调度边界，而不是物理必需的同步？
- 在模块内部 DAG 可重编排以后，提升了多少？
- 在跨模块整体链接以后，**比纯 native 模块又额外提升了多少**？
- 对于尚不存在 OpenMM Force 的 Tool S，在线化需要多少工作量？
- 在纯 MM、昂贵 MLP、QM 黑盒场景下，何时无法改善、为何无法改善？

**真正的学术贡献不是“融合”和“异构”这些词本身，而是可复用、可验证的 scheduling contract + link-time transformation + 明确的端到端证据。**

---

## 16. 尚未解决的设计决策（ADR backlog）

- **ADR-001**：Module ABI 使用纯 C ABI 还是 C++ 接口？（建议 C ABI 边界，C++ SDK 封装。）
- **ADR-002**：IR 是否构建于 MLIR？（优先复用通用 IR 基础设施，避免自造完整编译器。）
- **ADR-003**：如何安全暴露 OpenMM `CudaContext` 的 buffer/stream 而不绑定不稳定内部 ABI？
- **ADR-004**：跨模块邻居表共享最小协议是什么？
- **ADR-005**：可微力计算采用 source AD、VJP IR、手写 kernels 还是混合方案？
- **ADR-006**：SCF/可变步、动态邻居构造、CUDA Graph 更新怎样建模？
- **ADR-007**：混合 GPU/CPU 路径如何保证无 host-side 全量坐标复制？
- **ADR-008**：OpenMM 内置 MM/PME 对细粒度事件依赖的最小暴露方式是什么？
- **ADR-009**：缓存 bundle 的可复现、二进制兼容与撤销策略是什么？
- **ADR-010**：如何评估模块安装后是否值得 `specialized`，并自动退回 `native`？

---

## 17. 第一周/第一轮开发执行清单

- [ ] 固定 OpenMM、openmm-torch、CUDA、PyTorch、驱动、GPU 的可复现实验版本。
- [ ] 记录 `TorchForce` 与 `PythonTorchForce` 两种路径；确认实际用哪个版本。
- [ ] 用 Nsight Systems 确认 baseline 中的同步与 D2D copy。
- [ ] 实现 `Tool S = harmonic correction` 的纯 native CUDA 示例（可精确求能量/力）。
- [ ] 实现 C ABI / manifest 和 3 个 buffer ownership 规则。
- [ ] 与 OpenMM 插件链接，输出每步在线的力/能量。
- [ ] 设置包含性能时间线的 CI benchmark（专用 GPU 环境执行，不自动提交 PBS 作业）。
- [ ] 写 `D vs E` 的预注册性能实验协议，避免后验挑选胜利场景。

**第一阶段出口条件：** Tool S 能不引入 Torch 在线运行且通过物理测试；我们能够清楚地标出哪些时间损耗来自模块边界，哪些属于必要的科学计算。

---

## 18. 一句话定位

> **MOLINK 不是要求每个算法适应 OpenMM 的调度器，而是让科学算法携带可重编排的计算与调度语义，由链接器把它们压成一个有物理约束、异构优化、可缓存的在线 Runtime。**

**OpenMM 继续负责成熟的 MD 物理核心；MOLINK 负责让新的计算方法高效进入它，并有证据地消除多层 Runtime 的无谓开销。**
