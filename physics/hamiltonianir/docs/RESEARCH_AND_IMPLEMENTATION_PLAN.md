# HamiltonianIR — 研究与工程实施计划

> **2026-11-13 文档导航**：当前整体定位、目标架构和后续 Gate 见
> [PROJECT_DESIGN.md](PROJECT_DESIGN.md)。本文保留 2026-10-26 v0.1 计划；
> 下文预算、候选能力和原阶段表属于历史方案。当前实现见
> [architecture.md](architecture.md)，可执行语义见 [semantics.md](semantics.md)。

> **项目代号**：HamiltonianIR  
> **暂定副标题**：A Compilable, Verifiable Molecular Simulation System  
> **文档类型**：Research & Implementation Plan（可执行工程计划）  
> **版本**：v0.1  
> **日期**：2026-10-26  
> **资源上限**：100,000,000 LLM tokens（规划预算；不包含 GPU / CPU 计算资源）  
> **原稿状态**：Proposal / Pre-M0；下述模块按当时目标书写，当前进度以施工日志和对应证据为准。

---

## 0. Executive Summary

**HamiltonianIR 的目标不是重新发明 OpenMM，也不是简单开发一个更快的 MD 引擎。**

项目拟建立一套以哈密顿量及其物理语义为核心的 **领域中间表示（Domain-Specific Intermediate Representation, IR）**：从统一的物理声明出发，执行合法的符号变换、静态分析、求导、执行图优化和跨后端代码生成，再通过物理性质测试、差分测试与最小反例归约检验结果。

核心流水线：

```text
User Physical Program / Model Specification
                |
                v
       Hamiltonian Frontend
                |
                v
     HIR: Physical Semantics IR
                |
        +-------+--------+
        |                |
        v                v
  Static Analysis   Symbolic/AD Derivatives
        |                |
        +-------+--------+
                |
                v
     MIR: Computational Graph
                |
                v
      Verified Optimization Passes
                |
                v
       LIR: Execution / Kernel IR
                |
         +------+------+------+
         |             |       |
         v             v       v
  NumPy Reference    OpenMM    JAX
                           (CUDA later)
         \             |       /
          +------------+------+ 
                       |
                       v
       Validation / Differential Testing
                       |
                       v
      Minimal Reproducer & Evidence Report
```

**差异化主张**：编译物理模型的同时，保留清晰的语义与验证证据；优化不得悄悄改变用户声明的物理问题。项目优先保证正确性和可诊断性，其次才争取性能优势。

### 0.1 成功定义

项目成功不以“所有体系快于 OpenMM”为标准，而以以下结果为标准：

1. 一个具有明确语义、单位系统和可序列化表示的 HamiltonianIR。
2. 至少两种数值上可交叉校验的执行路径，其中之一为可信参考实现。
3. 能自动检出并尽可能定位有限集合的能量、力、`dU/dλ` 和模型组合错误。
4. 能记录每次 IR 优化的前提条件、数值影响、测试证据和适用范围。
5. 在选定工作负载中，具备可重复、可审计的性能分析和优化能力。
6. 形成独立于具体科学应用项目的可复用开源软件资产。

### 0.2 严格非目标

- **不在 M0–M2** 重写 PME、FFT、SHAKE、RATTLE 或成熟约束求解器。
- 不许诺所有后端 bitwise-identical；跨 GPU、编译器和数学库通常只能讨论约定精度内的一致性。
- 不将不同统计系综、不同 cutoff/switch、不同约束处理或不同长程静电约定的结果视为默认可比较。
- 不承诺自动证明所有热力学结论；有限差分和自由能闭环检验不是通用数学证明。
- 不将 ABFE、QM/MM、AA/CG 等复杂应用提前塞入最小可行版本。
- 不以修改现有研究仓库为前提；通过适配器、复制测试体系和独立基准集集成。

---

## 1. 问题定义、研究问题与创新边界

### 1.1 背景问题

当前分子模拟框架通常将以下不同层次的内容混在代码或 API 配置中：

- 物理模型：势能项、边界条件、约束、耦合参数和分区。
- 数值约定：截断、switch、PME、邻居表更新、混合精度。
- 执行机制：内核融合、任务调度、设备/主机数据迁移。
- 正确性判断：能量与力一致性、守恒量、系综性质、统计误差。

因此，在一个复杂模型出错时，经常难以判断问题属于**物理定义、数学变换、数值近似、实现 bug、积分器还是硬件后端**。

### 1.2 研究问题（RQ）

| ID | 研究问题 | 可证伪的检验方式 |
|---|---|---|
| RQ1 | 能否用显式类型和元数据描述分子体系的物理语义？ | 在限定特性集合内，无歧义往返序列化与参考执行；不支持的模型必须明确拒绝 |
| RQ2 | 能否对 IR 的优化建立机器可检查的前提条件？ | 引入有意不合法变换，验证 pass 拒绝或给出明确告警 |
| RQ3 | 能否跨执行后端追踪能量/力不一致来源？ | 缺陷注入实验中的检出率、定位准确率与归约成功率 |
| RQ4 | 能否在不改变声明模型的情况下提高效率？ | 固定语义和误差预算后，比较 latency、throughput、资源占用 |
| RQ5 | IR 能否兼容自由能、ML/MM 和多分辨率方法？ | 特性覆盖矩阵 + 守恒/梯度/端点/系综验证；失败案例同样报告 |

### 1.3 与既有引擎的分工

| 系统/组件 | 本项目预期角色 | 不替代的能力 |
|---|---|---|
| OpenMM | 成熟引擎后端和部分模型的对照基线 | 现有成熟积分器、约束、PME 等 |
| NumPy | 小规模、慢速、易审计的参考解释器 | 不承担大规模生产 MD |
| JAX | 可微分后端和原型优化验证 | 不假设所有算子自动适合 JIT |
| CUDA / Triton / 其他 | 后期定制内核后端候选 | 不预先承诺统一支持所有硬件 |
| GROMACS 等外部引擎 | 未来可选独立交叉验证 | 不要求其全面支持 IR 全部特性 |

**新颖性评估必须以同期公开文献/代码为准。** 正式论文立项前，单独完成 prior-art 审计，区分“现有工具已经支持的能力”与“本项目首次组合或实现的能力”；本文不先行宣称学术首创。

---

## 2. 体系架构

### 2.1 分层原则

1. **物理语义先于执行细节**：上层描述 *what*，下层决定 *how*。
2. **有效域显式化**：任何近似、变换与比较都附带适用条件。
3. **不支持即报错**：禁止隐式 fallback 改变被模拟的物理模型。
4. **参考路径永久保留**：优化路径始终拥有慢速 oracle 或其他可审计检查机制。
5. **所有 pass 可追溯**：记录输入 IR 哈希、输出 IR 哈希、pass、版本、配置和证据。
6. **以插件隔离外部后端**：避免把后端约束污染物理 IR。

### 2.2 四个主要层级

#### HIR — High-level Physical IR

表达：粒子及属性、拓扑、坐标空间、势能表达式、参数、λ、边界条件、约束、模型分区、精度与统计语义。

HIR 必须能回答：**这到底是哪一个物理模型？**

#### MIR — Mid-level Mathematical/Computational IR

表达：运算 DAG、可微分性、依赖关系、归约、邻居交互、长程算子、缓存对象、数据布局约束，以及能量/力/`dU/dλ` 的计算目标。

MIR 必须能回答：**同一个模型如何计算？**

#### LIR — Low-level Execution IR

表达：kernel/task 边界、内存生命周期、数据迁移、同步屏障、设备划分、计算流与并行归约策略。

LIR 必须能回答：**在哪个硬件上按什么顺序执行？**

#### VIR — Validation & Evidence Records（验证证据，不要求独立编译层）

记录：检验输入、适用条件、容差来源、实际结果、随机种子、环境、失败归因、最小反例、优化 pass 来源。

**注意**：VIR 记录不是数学形式证明；只有具备形式化证明依据的规则才可标注为 formally proven。

### 2.3 推荐最小数据模型

```python
@dataclass(frozen=True)
class PhysicalSystem:
    particles: ParticleTable
    topology: Topology
    boundary: BoundaryCondition
    constraints: tuple[Constraint, ...]
    parameters: ParameterSet
    energy_terms: tuple[EnergyTerm, ...]
    lambda_parameters: tuple[LambdaParameter, ...]
    semantics: PhysicalSemantics

@dataclass(frozen=True)
class EnergyTerm:
    name: str
    operator: EnergyOperator
    selection: ParticleSelection
    parameter_refs: tuple[str, ...]
    units: str
    differentiability: DifferentiabilityContract
    assumptions: tuple[Assumption, ...]

@dataclass(frozen=True)
class PhysicalSemantics:
    coordinate_unit: str
    energy_unit: str
    charge_unit: str
    electrostatics: ElectrostaticsPolicy
    exclusions: ExclusionPolicy
    cutoff_and_switch: CutoffPolicy
    periodicity: PeriodicityPolicy
```

此代码仅为接口草案；实际实现应设计稳定 schema，避免 Python 内部对象成为唯一序列化标准。

### 2.4 类型、单位及语义约束

- 对长度、能量、电荷、质量、时间、温度及其组合进行维度检查。
- 区分 atom/particle ID、group ID、index space、拓扑索引与局部邻居索引。
- 区分势函数定义、pair exclusions、1–4 scaling、long-range correction。
- 显式记录 PBC 维数、盒矩阵、最小镜像约定和无周期条件。
- 明确 differentiable / piecewise differentiable / non-differentiable / stochastic operator。
- 区分 `U(q; λ)`、`∂U/∂q`、`∂U/∂λ`；**力**定义为 `F = -∇_q U`。
- 对约束后的动力学量和原始 unconstrained force 作显式区分。
- 对混合模型的 energy ownership、双重计数、边界项进行静态审计。
- λ 作为模型参数，不得悄悄混入坐标、速度或随机变量命名空间。

---

## 3. 核心工作包（Work Packages）

### WP1 — Frontend、Schema 与 IR 验证器

**目标**：将小型物理体系编译为强约束、可持久化的 HIR。

**工作项**：

1. 版本化 JSON/YAML schema（外部模型输入）；禁止执行任意嵌入脚本。
2. API 构造器、AST、schema validator 与 normalized IR printer。
3. 显式单位检查、选择器检查、符号解析和参数引用有效性检查。
4. IR 规范化、稳定哈希、语义兼容性检测。
5. 特性声明（feature flags/capability manifest）；不能生成的后端及时报错。

**初始支持**：harmonic bond、harmonic angle（可延后至 M1）、Lennard-Jones、有限尺寸直接 Coulomb、线性 λ 插值、vacuum 与有限范围 PBC。

**验收**：合法输入可 round-trip；无效单位、非法 atom index、悬空参数、冲突约定必须得到确定性的错误。

### WP2 — Reference Interpreter 与导数

**目标**：建立慢但可信、结构简单、可逐项检查的数值基线。

**工作项**：

1. NumPy 实现基础势能，采用可审计的标量/向量参考公式。
2. 逐项报告 `U_i`、`F_i`、必要时的 virial 和 `dU_i/dλ`。
3. 解析导数和有限差分互检，差分步长按量纲和误差尺度选择。
4. 与 OpenMM 同语义小体系交叉比较；特别检查单位和 exclusions。
5. 设计 floating-point error budget：绝对误差、相对误差、力分量尺度、统计指标分开定义。

**验收**：具代表性的基础体系通过相应梯度、对称性及跨后端数值测试；误差阈值由实际参考数据校准并进入版本库，不预先声称单个万能阈值。

### WP3 — Optimization Passes 与合法性验证

**目标**：仅在可声明、可测试的条件下变换 MIR/LIR。

**候选 pass**：

- 公共子表达式消除、常量折叠。
- 力项融合；当依赖、数据布局或浮点次序导致风险时保留分离策略。
- 邻居列表共享（仅适用于几何判据、周期处理、cutoff 兼容的算子）。
- 数据布局、张量 shape、索引重映射优化。
- 中间结果复用与内存生命周期分析。
- 多状态共用不随 λ 变化的中间量（必须证明/验证状态独立性）。
- 内核融合与 launch 减少（仅在 LIR 且带误差评估后实施）。

每个 pass 必须输出：

```text
Pass ID / Version
Preconditions
Before IR Hash
After IR Hash
Expected semantic equivalence level
Numerical tolerances and error model
Validation suite IDs
Fallback / rollback metadata
```

**验收**：对于故意违反前提条件的输入，pass 被拒绝或产生可跟踪的 unsafe 标记；符合前提条件的输入通过相应回归。

### WP4 — Physics Validation / Differential Fuzzer / Delta Debugger

**目标**：将“模拟跑炸了”转化为带分类和最小复现的错误报告。

**检验类型**：

- **微分一致性**：`F ≈ -∂U/∂q`；适用时 `∂U/∂λ` 互检。
- **对称性/不变量**：平移不变性；在势能、边界和外场条件许可时才测试旋转不变性。
- **成对相互作用**：适用时检查交换对称性、作用反作用与对称的 exclusions。
- **数值稳定性**：极短距离、碰撞、cutoff/switch 邻域、λ 端点与 singularity 防护。
- **系综验证**：与具体积分器、恒温器、约束和统计检验方式绑定；单点力对照不能替代系综检验。
- **自由能路径**：端点 Hamiltonian、路径连续性/可微性、导数和闭环一致性；统计误差单独建模。
- **跨后端**：只有声明的物理与数值约定兼容，才比较能量/力/轨迹统计性质。
- **有意缺陷注入**：错误单位、遗漏 exclusions、符号反转、λ 端点错误、力/能不一致、重复能量计数。

**Fuzzer** 生成受约束的小型体系，支持可复现随机种子和边界情况偏置。**Delta debugger** 缩减粒子、势项和输入参数，直到得到可独立复现且仍满足失败判据的最小样例。

**验收**：建立带缺陷标签的注入数据集，报告检出率、误报率、定位 Top-k 准确率、最小化成功率与计算开销；不只展示成功案例。

### WP5 — 后端与执行运行时

**顺序**：NumPy reference → OpenMM adapter → JAX adapter → 定制 CUDA/Triton kernel（按收益决定）。

后端统一接口草案：

```python
backend = compile_model(
    physical_ir,
    target="openmm",
    observables=["energy", "forces", "dudlambda"],
    precision_policy="declared",
)
result = backend.evaluate(positions, box=box, lambdas={"q": 0.5})
```

- OpenMM 后端应区分可直接映射的内建 `Force`、需要 `CustomForce` 的表达式、当前不支持的操作。
- JAX 后端采用单独的 shape/dtype/compilation cache 方案，不默认支持所有 OpenMM 语义。
- 定制 CUDA 后端不得要求重写完整 MD；先针对被 profiler 证实的瓶颈设计小范围 kernel。
- 对多 GPU/CPU-GPU 划分仅保留可扩展接口，避免早期陷入通信复杂性。

**验收**：每个新后端上线前必须通过 capability matrix、reference corpus、缺陷注入、精度回归与性能基准；不支持的能力不得静默近似。

### WP6 — Runtime Profiler 与 Autotuner

**目标**：将性能瓶颈映射到明确的 MIR/LIR 节点。

采集：kernel duration、launch 次数、host-device transfer、memory high watermark、neighbor-list cost、同步等待、compile time、steady-state throughput。

优化目标采用多目标约束：在满足**物理语义和数值误差预算**的前提下，分别优化首次编译时间、单步延迟、长轨迹吞吐或多副本总吞吐。

Autotuner 首期只在有限可控参数空间内搜索，并将硬件、driver、后端版本、形状与精度配置写入 cache key。

**验收**：同一基准条件可重复得到配置和指标；优化回退由自动测试触发，而不是仅依赖人的肉眼检查。

### WP7 — 科学应用扩展

仅在核心 IR、reference 和诊断机制稳定后开放以下适配器：

1. **Alchemical/ABFE**：状态参数、softcore、charge decoupling/annihilation、端点和 `dU/dλ`；区分热力学语义与具体采样协议。
2. **ML/MM**：区域 L/I/O、energy ownership、边界修正、双重计数审计、梯度一致性；不预设任何一个 ML 模型为标准。
3. **QM/MM**：QM 能量/力 provider 接口、embedding 声明、缓存有效性和耦合项审计；不在核心中实现量化学求解器。
4. **AA/CG 多分辨率**：映射、耦合区、力分配和状态依赖项，并显式记录随分辨率变换产生的模型偏差。
5. **HREMD/多副本**：把热力学状态、配置交换和采样运行时分离；禁止将交换调度伪装为 Hamiltonian 等价变换。

这些适配器是*独立扩展包*，不得成为 M0–M2 合并主干的阻塞条件。

---

## 4. 里程碑、依赖与 Gate

> 不用空泛日期定义进度；以测试和交付证据作为进入下一阶段的条件。每个 Gate 需产出 `evidence/<milestone>/` 下的机器可读报告。

| 阶段 | 目标与范围 | 必须交付 | Go / No-Go 标准 |
|---|---|---|---|
| **M0 — Interpreter** | Schema、基础 HIR、NumPy reference、基础力检查 | 可安装包、IR 样例、单元/性质测试、错误示例 | 支持特性无语义歧义；测试能识别故意错误 |
| **M1 — OpenMM Parity** | OpenMM adapter，数值约定匹配 | capability matrix、跨后端 corpus、比较报告 | 只在同语义配置下比较；差异可分项解释 |
| **M2 — Validation Engine** | Fuzzer、归约、失败分类、VIR | 缺陷注入库、诊断报告、reproducer 导出 | 对预定义缺陷集给出可复现定位结果 |
| **M3 — MIR & Passes** | 计算 DAG、静态检查、可追溯变换 | pass registry、合规检查、before/after evidence | 每一优化 pass 有适用条件和回归 |
| **M4 — JAX Backend** | 第二条可微执行路径 | JAX adapter、梯度/性能报告 | 支持范围内一致，超出范围明确拒绝 |
| **M5 — Kernel Optimization** | profiler 指导的 LIR/融合内核 | profile corpus、特定热点内核、回退策略 | 至少一个经公平测量的获益场景，且语义合格 |
| **M6 — Scientific Extensions** | ABFE、ML/MM 等选择性拓展 | 一个深度验证的应用 adapter + case study | 解决可被外部复现的具体科学/工程问题 |
| **M7 — Release & Publication** | API、文档、基准与论文 | tag、release、技术报告/稿件、复现脚本 | 从干净环境可重跑核心验收测试 |

### 4.1 阶段依赖关系

```text
M0 --> M1 --> M2 --> M3 --> M5 --> M7
  \                  \
   +-----------------> M4 --+
                              \
                               +--> M6 --> M7
```

M2 的缺陷注入与验证基础要在 M3 大规模引入优化前完成；M4 可并行推进，但不能绕过统一验证标准。

### 4.2 M0 的最小任务拆分（第一批 Issue）

| Issue | 任务 | 产物 | 完成判据 |
|---|---|---|---|
| #001 | IR schema v0 及版本策略 | `schemas/physical-ir-v0.json` | 合法/非法样例解析稳定 |
| #002 | 维度和单位系统 | `hamiltonianir/units/` | 维度冲突被拒绝 |
| #003 | Particle/Topology/Selection | `hamiltonianir/hir/` | ID/索引/引用约束通过 |
| #004 | Harmonic/LJ/Coulomb 能量算子 | `hamiltonianir/operators/` | 小体系解析能与 reference 一致 |
| #005 | NumPy interpreter | `backends/numpy_ref/` | 能量可逐项分解 |
| #006 | Forces 与 `dU/dλ` | `hamiltonianir/derivatives/` | 有限差分/解析导数适用性测试通过 |
| #007 | IR normalization 与 content hash | `hamiltonianir/serialization/` | 相同语义的规范化输入稳定散列 |
| #008 | Validation rule API | `validation/` | 可注入并检出至少 3 类已知错误 |
| #009 | Golden corpus 和 reproducibility manifest | `tests/corpus/` | 固定环境重跑得一致诊断结果 |
| #010 | CLI：validate / inspect / evaluate | `cli/` | README 的一条命令跑通完整 M0 demo |

> 注：Issue ID 为草案中的逻辑编号，不表示已经在 GitHub 创建。

---

## 5. 科学正确性测试矩阵

| Test | 适用范围 | 不满足时应怎样处理 |
|---|---|---|
| Units/dimensions | 所有支持算子 | 编译期硬失败 |
| Energy decomposition | 具备分项定义的模型 | 输出差异项和约定元数据 |
| `F = -∇U` | 确定性、可微势的光滑区域 | 数值误差分析；在奇点/非光滑点明确跳过并注明原因 |
| `dU/dλ` | 可微的 alchemical path | 端点/软核区域单独测试；不假设所有点可微 |
| Translation invariance | 不依赖绝对位置的模型 | 拒绝不适用测试，不判错 |
| Rotation invariance | 边界/外场允许的模型 | 在非旋转对称周期盒下禁用该判据 |
| Pairwise symmetry | 满足相应物理假设的 pair force | 定位 pair operator、exclusion 或 neighbor bug |
| Cutoff/switch | 使用截断或切换函数的模型 | 检查约定和分段行为，不假设处处光滑 |
| PBC consistency | 支持周期边界的模型 | 与盒形及镜像规则共同解释差异 |
| NVE drift | 明确积分器、步长、约束设置的模拟 | 统计量随步长/精度分析，非单值硬断言 |
| NVT distribution | 明确恒温器、采样充分的模拟 | 用统计检验及误差条，不用轨迹逐帧对齐 |
| ABFE endpoints | 状态路径已声明 | 与原始端点 Hamiltonian 单独对照 |
| Free-energy cycles | 具备可定义循环的热力学状态网络 | 报告估计值、置信区间和系统误差，不称“数学证明” |
| ML/MM boundary | 明确的 ML/MM 分区接口 | 梯度/能量 ownership 检查，定位重复计数 |

### 5.1 缺陷注入基线

至少覆盖：力符号反转、单位错配、LJ 参数混用、漏掉 1–4 scaling、PME/cutoff 语义冲突、不同 λ 状态误复用缓存、非光滑边界、ML/MM 双重计数。

每个缺陷用 `failure_class`、`expected_rule_ids`、`seed`、`smallest_known_case`、`repro_command` 标注。

### 5.2 报告格式

```json
{
  "schema_version": "0.1",
  "physical_ir_hash": "<hash>",
  "backend": "openmm",
  "backend_version": "<version>",
  "environment_id": "<fingerprint>",
  "precision_policy": "mixed",
  "checks": [
    {
      "rule": "force_gradient_consistency",
      "applicable": true,
      "status": "fail",
      "metrics": {"max_scaled_residual": 1.7},
      "tolerance_policy_id": "force_fd_v1",
      "reproducer": "reproducers/case_0001.json"
    }
  ]
}
```

该 JSON 仅示意字段，不声称指标值来自实际计算；正式 schema 需要锁定版本和向后兼容规则。

---

## 6. 性能研究计划与公平比较

### 6.1 指标

- **Correctness first**：优化输出满足同一模型语义与预设误差预算。
- **Latency**：一次 energy/force evaluate 的端到端延迟。
- **Throughput**：固定任务单位下的 steps/s 或 evaluations/s。
- **Compile cost**：第一次编译耗时与缓存命中后的费用。
- **Memory**：peak GPU VRAM、host RAM、数据迁移字节。
- **Parallel efficiency**：batch、multi-state/multi-replica 并行扩展。
- **Diagnostic overhead**：验证/追踪功能的开启和关闭成本。

### 6.2 基准分组

1. **Tiny**：2–100 粒子；参考实现、梯度和边界情况。
2. **Small**：100–5,000 粒子；非键/键合混合、CPU↔GPU 往返的开销。
3. **Medium**：5,000–100,000 粒子；邻居表、归约和 PME/长程委派开销。
4. **Multi-state**：相同坐标、不同 λ 的 batch energy/force；只对合法可复用部分缓存。
5. **ML/MM**：围绕已固定的 ML potential、分区与 neighbor policy 测量。

数字是测试规模分组，不代表所有基准都会在早期执行。

### 6.3 公平对照协议

- 固定物理模型、粒子数、密度、盒、exclusions、PME 精度、cutoff、switch、约束、积分器及步长。
- 明确 warmup、JIT/compile、CUDA 同步位置、统计重复次数和误差条。
- 标明硬件、driver、CUDA/toolkit、后端版本、精度与 GPU 电源/时钟条件。
- 区分“只算力”“完整积分步”“多副本总吞吐”，不能混用。
- 保留变慢和失效的结果；不能只挑获胜样本。
- 如果等价性/精度验证失败，性能结果标记为**不可比较**，不能用于速度结论。

---

## 7. 推荐仓库结构

```text
HamiltonianIR/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── architecture.md
│   ├── semantics.md
│   ├── developer-guide.md
│   ├── testing-and-evidence.md
│   ├── benchmarks.md
│   └── adr/
├── schemas/
│   ├── physical-ir-v0.json
│   └── evidence-v0.json
├── src/hamiltonianir/
│   ├── hir/
│   ├── mir/
│   ├── lir/
│   ├── units/
│   ├── operators/
│   ├── derivatives/
│   ├── serialization/
│   ├── passes/
│   ├── validation/
│   │   ├── rules/
│   │   ├── differential/
│   │   ├── fuzzing/
│   │   └── reducer/
│   ├── backends/
│   │   ├── numpy_ref/
│   │   ├── openmm/
│   │   ├── jax/
│   │   └── cuda/          # later
│   ├── runtime/
│   └── cli/
├── extensions/
│   ├── alchemical/        # later
│   ├── mlmm/              # later
│   ├── qmmm/              # later
│   └── multiresolution/   # later
├── tests/
│   ├── unit/
│   ├── properties/
│   ├── cross_backend/
│   ├── defect_injection/
│   ├── corpus/
│   └── regression/
├── benchmarks/
├── examples/
├── reproducibility/
├── evidence/
└── scripts/
```

### 7.1 版本与兼容规则

- 公共 IR schema、validation report schema、用户 Python API 分别版本化。
- backend plugin 声明支持的 schema 和 feature set；功能升级不允许隐式改变旧模型结果。
- 每次改变物理语义约定，必须新增迁移说明、golden corpus 与对比报告。
- 对编译缓存采用语义 IR 哈希 + pass 配置 + 后端版本 + 运行环境标识；哈希**不是**物理正确性的证明。

---

## 8. 100M tokens 研发预算

> 这是 LLM 编码、审查、测试生成和文档工作的规划配额，**不是**质量或成果的保证。每个阶段独立记录实际使用量。到达 Gate 失败时允许停止投入，而不是为了“用满 tokens”继续扩张。

| 工作包 | 预算（M tokens） | 比例 | 重点 |
|---|---:|---:|---|
| IR 与类型系统（WP1） | 20 | 20% | Schema、HIR/MIR、静态语义与稳定 API |
| Reference / OpenMM / JAX 后端（WP2 + WP5） | 15 | 15% | 独立数值实现及交叉验证 |
| Validation / Fuzzer / Delta Debugger（WP4） | 20 | 20% | 发现错误、定位错误、生成最小复现 |
| CUDA/Kernel 优化（WP3 + WP5） | 20 | 20% | 优化 pass、LIR、受控 kernel fusion |
| Profiler / Autotuner（WP6） | 10 | 10% | 性能证据、设备配置和选择策略 |
| 基准测试与复现基础设施 | 10 | 10% | CI、环境记录、正确性/性能 corpus |
| 文档、论文、发布 | 5 | 5% | 技术规范、release、论文证据 |
| **合计** | **100** | **100%** | |

### 8.1 Token 支出控制

- 每项任务必须先有 issue、验收标准、最小测试与允许修改目录。
- 编码代理不得自主拓展支持的物理模型范围。
- 每轮开发：`spec → tests → implementation → compare → review → merge`。
- 每个 PR 必须报告：变更文件、测试结果、已知失效、对应 Gate、使用量。
- 优先用小而严密的物理问题验证架构，不通过连续堆砌功能掩盖根本设计问题。
- Gate 未过时，后续预算不自动解锁；可以重排，但需留下 ADR。

---

## 9. 风险登记册与停止条件

| 风险 | 典型症状 | 缓解/停止策略 |
|---|---|---|
| IR 语义过于宽泛 | 同一对象需要大量互相矛盾的 flag | 缩减 M0 特性，拆分语义类型；拒绝不兼容输入 |
| 误将数值相近当物理等价 | cutoff/PME/约束不同却通过比较 | capability + physical semantics fingerprint 必须先匹配 |
| 自动微分跨越非光滑点 | λ 端点或截断附近梯度不可靠 | 显式不可微域及分段测试，必要时拒绝求导 |
| 优化改变积分器/统计性质 | 单点力一致但轨迹统计错误 | 拆开势函数、积分和采样验证；长期统计单独验收 |
| Fuzzer 误报泛滥 | 大多数失败来自 reference 缺陷或容差 | 分层 oracle、tolerance 校准、人工审计故障分类 |
| CUDA 工程吞噬主线 | 大量 kernel 代码，IR/validation 无进展 | M2/M3 Gate 未过不得大规模写 CUDA |
| 后端兼容矩阵爆炸 | 所有功能 x 所有后端难以维护 | capability manifest + 拒绝策略 + 优先级排序 |
| benchmark 失真 | 不同物理精度与系统配置混比 | 比较前强制语义和误差合同一致 |
| 研究适配器污染核心 | ABFE/MLMM 特例影响所有 API | 扩展包隔离，新增核心特性必须有通用意义 |
| token 预算驱动无效工作 | 提交量很高但无法复现与发布 | 以 Gate、测试证据和最小成果为主；允许提前结项 |

### 9.1 明确的 Kill / Pivot Criteria

- **M0 失败**：基础 IR 无法对受限体系给出稳定语义；暂停功能扩张，重做类型/单位设计。
- **M1 失败**：无法解释和消除同语义参考模型的差异；先修 reference 或缩小支持集合。
- **M2 失败**：验证系统在缺陷注入集中没有实际诊断价值；转为“小而精”的物理测试库，避免伪自动定位宣传。
- **M3 失败**：大部分优化难以描述安全前提；减少自动 pass，保留分析工具和保守变换。
- **M5 失败**：公平 benchmark 中性能无收益；**不强求自研内核**，保留 IR + validation 的独立价值。

---

## 10. 科学发表与开源成果

### 10.1 最小可发表主张（候选；须证据支持）

1. 一套明确分离物理语义、数学计算图、执行图的 molecular Hamiltonian IR。
2. 一套能够在跨后端环境中执行并归约物理语义错误的验证机制。
3. 在受限但有代表性的分子模型中展示合法优化、诊断收益和开销。

### 10.2 推荐研究产出顺序

- **Software release**：文档、API、最小 examples、可复现容器/环境。
- **Technical report**：IR 语义、设计约束、验证规则及已知边界。
- **Benchmark & defect corpus**：公开负面案例，记录失败定位与成本。
- **Research paper**：通过严格 prior-art review 和科学对照后，再确定真正成立的创新声明。
- **Application paper（可选）**：以 ABFE 或 ML/MM 的一个具体研究问题为案例，不让应用论文取代平台自身的评估。

---

## 11. 开发执行协议（给 Coding Agent）

> 将本节复制到 agent 的工作任务顶部；每个 issue 需补充对应的具体目录与验收数据。

```text
Project: HamiltonianIR
Priority order: Physical correctness > Reproducibility > Diagnosis > Performance > Feature count

Rules:
1. Read this plan and the current docs/architecture.md before editing.
2. Work on exactly one issue or milestone-scoped task at a time.
3. Do not expand supported physics or backend APIs without an ADR.
4. For every physical operator, supply assumptions, units, reference tests,
   force consistency checks, and unsupported-domain behavior.
5. Do not silently substitute a different Hamiltonian, cutoff, PME policy,
   electrostatics model, constraint policy, or ensemble.
6. Keep existing research repositories untouched unless a specific change
   is requested; use adapters and isolated example inputs.
7. Every optimization must preserve a fallback and log semantic/numerical risks.
8. Before declaring success, run the tests and publish the exact commands,
   environment, outputs, known failures, and a minimal reproduction.
9. Never claim speedup before semantic equivalence and fair benchmarking.
10. Report not implemented, unverified, experimental, and validated separately.

Required task report:
- Objective / scope
- Files changed
- Semantics and assumptions
- Tests run (commands and results)
- Open limitations / regressions
- Evidence path
- Next dependent issue
```

---

## 12. 项目启动的第一个可运行 Demo

**场景**：一个带 Harmonic bond 和 Lennard-Jones 的小分子体系，增加一个简单的、显式声明的 λ 插值项（是否周期取决于测试夹具）。

**预期命令行体验（尚未实现）**：

```bash
hamir validate examples/m0_demo.json
hamir inspect examples/m0_demo.json --show-units --show-energy-terms
hamir evaluate examples/m0_demo.json --backend numpy --observables energy,forces,dudlambda
hamir check examples/m0_demo.json --rules units,force-gradient,lambda-gradient
hamir reproduce evidence/m0/failures/case_001.json
```

**M0 Demo 的完成定义**：

- 有可追溯的输入 IR 与版本。
- NumPy evaluator 给出能量逐项分解和 `F`。
- 适用的 `dU/dλ` 结果可用独立手段检验。
- 系统能主动识别一个故意注入的力符号或单位错误。
- 错误被精确定位到一个 operator/parameter 或至少一个可靠的最小复现。
- 第三方从干净环境按 README 步骤能够复现成功与失败报告。

**M0 完成前禁止**：着手自研完整 PME/FFT；声称生产级 MD engine；将 ML/MM 或 ABFE 高阶功能合入核心 API；用性能截图替代数值和物理验收。

---

## 13. 即刻执行清单

- [ ] 建立独立仓库 `HamiltonianIR`，添加许可证、README 和项目规范。
- [ ] 将本计划作为 `docs/RESEARCH_AND_IMPLEMENTATION_PLAN.md` 纳入版本控制。
- [ ] 编写 `docs/semantics.md` 的 M0 支持范围、单位政策、错误行为。
- [ ] 创建 `schemas/physical-ir-v0.json`，先只支持必要的基础 operator。
- [ ] 建立 `tests/corpus/` 的至少三个解析可验证小体系。
- [ ] 按 #001–#010 创建 issues，并分别定义输入/输出和验收。
- [ ] 完成 NumPy reference 与力、λ 导数验证。
- [ ] 构造最小缺陷注入实例，验证错误检测。
- [ ] 通过 M0 Gate 后再启动 OpenMM adapter。

## 14. 一句话原则

> **不要编译一个“看起来能运行”的 MD 程序；要编译一个物理语义清楚、错误可诊断、优化可追溯的 Hamiltonian。**

---

### 附：主要术语

- **HIR**：物理语义高层中间表示。
- **MIR**：数学/计算图中间表示。
- **LIR**：低层执行与 kernel 调度表示。
- **VIR**：验证证据与报告记录（不是自动形式证明）。
- **Reference oracle**：独立且相对简单的参考实现；它本身也需要测试。
- **Semantic equivalence**：在声明前提下模型或变换保持给定的物理语义，不等于浮点结果逐 bit 相同。
- **Differential testing**：对可比较的后端/实现输出按适当误差模型作对照。
- **Delta debugging**：在维持失败判据的条件下缩减复现所需输入。
- **Gate**：由验收和证据控制的阶段准入条件。
