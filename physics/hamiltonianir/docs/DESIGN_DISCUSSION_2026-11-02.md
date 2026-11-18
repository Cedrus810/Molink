# HamiltonianIR 设计讨论整理（2026-11-02）

> **2026-11-13 续接导航**：本文保留用户原话、历史事实及当时未确认的建议。
> 当前整体设计见 [PROJECT_DESIGN.md](PROJECT_DESIGN.md)，实现状态见
> [architecture.md](architecture.md)。本次整理未替用户确定 MOLINK 最终分工或升级失败政策。

## 必读（开工前全部读完）

- `docs/RESEARCH_AND_IMPLEMENTATION_PLAN.md`：v0.1 设计稿（2026-10-26），仍是正文基准；本文不修改它。
- `docs/PRIOR_ART_AUDIT_2026-11-02.md`：和 MDIR 撞车的 prior-art 审计，本文第 2 节的部分事实来自它。
- `docs/HANDOFF.md`：现有 M0–M4 + WP6 的实现和证据声明（本文写作时未复跑）。
- `/home/ruigengji/molink/CLAUDE.md`：MOLINK 的定位、2026-10-29 的合并决定（openmm_kokkos 并入 MOLINK）。
- `/home/ruigengji/JAXPBSA/README.md`：用户指给 Claude 看的案例（"你看 我的jaxpbsa"），有对照 Amber `MMPBSA.py` 的逐项结果。
- `/home/ruigengji/L-IPS/2.5/README.md`：用户举的"改 PME"类插件实例（CWLD 局部电荷响应，OpenMM CUDA 插件），见 1.6、F11。
- `/home/ruigengji/EET/README.md` 和 `/home/ruigengji/EET/Enzyme_Electronic_Topology_6A_Design.md`：用户的电荷编译项目，QM/MM/ML 不统一问题的实例，见 1.6、F12。

## 0. 本文怎么读

- 第 1 节：用户 2026-11-02 在对话里的原话，逐字照录，按主题分组。
- 第 2 节：可核对的事实，每条写明来源和核实状态。
- 第 3 节：用户已经否定过的 Claude 的理解，避免下一个窗口重复。
- 第 4 节 `未确认（Claude 推断）`：Claude 的整理和建议，**用户确认前不算定案**。接手窗口只照第 1、2 节开工。

---

## 1. 用户原话（2026-11-02，逐字）

### 1.1 项目范围与愿景

> ./ruigengji/HamiltonianIR 你可以看到这个项目  我俩人 想到同一个idea 装车 （但是我自己忘记了项目

> 但是 我的 HamiltonianIR 不止这些

> 其实我是对面 哪个项目更大的玩意儿。。。 但是  对面撞了

> \[
> H(q,p;\lambda)=K(p)+U_{\mathrm{MM}}(q;\lambda)+\Delta U_{\mathrm{ML}}(q;\lambda)
> \] 是 这样的 我们是一个神奇 的玩意儿

> 把分子模拟中的 Hamiltonian 变成一种可编译、可分析、可验证的中间表示。
>
> 不是让用户选择用 OpenMM、GROMACS、JAX 还是 CUDA，而是让用户声明自己究竟要模拟什么物理体系。 是 一个 十分雄心的玩意儿

### 1.2 撞车与预印本

> 问题是 我俩撞了 就是我需要先搞预印本（

> 主要是忘了一周太无语了

> 我俩晚了一个月 （互相不知道对面 但是对面没文章 那就不要怪我

> 问题是我俩 属于 奇怪的 撞车 我避开不是不行（ 有办法。。。我俩偏重不一样 而且 我 不是主项目。。。（是吧。。。）

> 所以预印本  和我虽然撞了 对面 甚至 没发现 这玩意儿 的 巨大应用

### 1.3 和其他项目的关系（Kokkos、MOLINK）

> 我这个和别项目搭配一起卖（ 啊。。。

> KOKKOS 答案是这玩意儿。。。 （ 作为 桥 修道一起

> molink  然后 我我已经 通用 巨大kokkos 底座 去 接各种算法。。。 这样 乱七八糟 就接进来了（是的我已经快速合项了

> 问题是 MOLINK 的意思 是乱七八糟算法 接进来 。。。（然后 我想让HamiltonianIR 负责重编译 逻辑 就行了 （因为算法可能会很复杂

> 不是 你这么想 好比说 我有一个 侧边车的cv1 （咋调度  ） 我有一个ML （咋调度 ）→ HamiltonianIR

### 1.4 用户贴出的架构图

> 不是啊
>
> ```text
> Hamiltonian / Thermodynamic Program
>
> Force Field · ML/MM · QM/MM · Alchemical λ · AA/CG
>
>
> HamiltonianIR
>
> 类型检查 · 自动微分 · 力图优化 · 物理一致性分析
>
>
> OpenMM
>
>
> CUDA / Triton
>
>
> JAX
>
>
>
>
> Physical Oracle + Differential Testing
>
> 能量/力 · 守恒律 · 系综 · 自由能闭环 · 跨后端检查
> ```
>
> 你看 我的jaxpbsa （

### 1.5 定位：底盘与插件

> 这样的 我们 的玩意儿 完全偏向到了 一个 把各种奇怪的生物学家写出来的  奇怪玩意儿装进底盘的玩意儿

> 好比说我开发了 一个xxx 算法 这么塞进去 然后 我这个算法就可以吃进去（大概？ ）（是这样 生物学家 代码写的很糟糕

> （ 防止 ambertools 那种爆炸到没法维护的情况 所以万物皆插件 （ 我的逻辑

> 万物皆插件 你的代码 插进来 然后八百年不维护   然后 我没办法踢走 （不行）

### 1.6 插件是什么、为什么要共同底座（2026-11-02 后续对话）

> 不着急冲刺 （来  我给你搞了一个 新的idea  这样 我们就比他强了

> 插件底盘  我们的 东西  是 类似于 jaxpbsa 这种抽象插件     和第二天给你整一个 pme改改改的抽象插件 （ 不是 plumed 那种 玩意儿

> 有啊 别问了 有 就在我项目下面/home/ruigengji/L-IPS/2.5 再说了我随口举例子 然后你就在这是否在套我话啊

> 我说白了 就是 很多项目的 很多新算法 （交付文档写的很清楚啊） 算法这个样子 你塞进去 你拔出来

> 而且 你看嘛qm /mm/ml汉弥敦都不统一

> 这个玩意儿 我也设计了 类似项目（  其实雄心可以那么做（ 电荷我也开始处理了

> 我说了我们俩项目看起来一样 但是不太一样就在这里

> /home/ruigengji/EET

> 我现在就是 我手头 这一大堆项目 要搞一个 巨大的共同底座  要不不好设计了（这下你理解了吧

---

## 2. 事实（附来源）

| # | 事实 | 来源 | 核实状态 |
|---|---|---|---|
| F1 | MDIR（`vv137/mdir`，"An MLIR-based compiler stack for general-purpose molecular dynamics"）仓库建于 `2026-09-29T06:13:20Z`，最近 push `2026-11-02T07:07:56Z`，0 star，MIT | GitHub API `repos/vv137/mdir` | Claude 2026-11-02 查过 |
| F2 | MDIR `docs/paper/` 有白皮书 *MDIR: A Compiler for Molecular Dynamics*，署名 "Minsoo Kim — white paper of the first milestone, October 2026"，有 13 章 md 和 `tex/` 目录；页面上没有 arXiv / ChemRxiv / DOI | GitHub 页面 | 查过（WebFetch 摘要，不是逐字全文） |
| F3 | MDIR README 没有提到：自由能、alchemical、λ、FEP、MBAR、QM/MM、MM-PBSA / 隐式溶剂 / PB、增强采样 / CV / metadynamics、粗粒化。提到了：ML 势是 M3 里程碑（metatomic、AOTInductor、PaiNN，进行中）；JAX adapter 在计划中 | GitHub README | 查过（WebFetch 摘要）；roadmap 文件**未读** |
| F4 | MDIR 有 PR #10，加 alchemical 去耦、softcore、dH/dλ、MBAR 能量 | `PRIOR_ART_AUDIT_2026-11-02.md` | PR 本身未读；roadmap 写明去耦 + dU/dλ + MBAR 已完成（见 F13） |
| F5 | HamiltonianIR 设计稿 v0.1 和 `openmm_kokkos/OpenMM_Kokkos_Hybrid_Execution_Plan.md` v0.1，日期都是 2026-10-26 | 两份文件的文件头 | 读过 |
| F6 | HamiltonianIR 顶层文件的修改时间：最早 10-26；README / LICENSE 10-27；`docs/`、`evidence/`、`scripts/` 有 11-02 的改动 | 对项目根目录做的不递归 `ls` | 查过（只看了顶层） |
| F7 | HANDOFF 声明：M0–M4 + WP6 代码 10-26 完成，145 个测试通过；OpenMM parity 能量 5.6e-17、力 1.2e-15；M2 缺陷库"检出 4/4，误报 0" | `docs/HANDOFF.md` | **未复跑** |
| F8 | 2026-10-29 决定合并项目：openmm_kokkos 搬到 `molink/projects/openmm-kokkos/`，插件名 `MOLINKForce`，原目录冻结；JAXPBSA、openmm-ES、toykits 等以后再并入。HamiltonianIR 不在当时的合并清单里 | `/home/ruigengji/molink/CLAUDE.md`（里面的用户原话由另一个窗口记录，本窗口没见过原消息） | 读过 |
| F9 | JAXPBSA 在 S4 体系上对照 Amber `MMPBSA.py`：ΔE_coul 3.5e-5 rel，ΔE_LJ 4.4e-5 rel，ΔG_PB +0.55%；误差定位在孤立配体的求解（δΔG_PB ≈ −δG_L）。1YCR 上 ΔG_PB 差 −2.9%，README 写 "the remaining few percent are not yet decomposed" | `JAXPBSA/README.md` | 读过；数字**未复跑** |
| F10 | OpenMM-Het 结论为负（bonded 放 CPU，0.95–0.99×）；openmm_kokkos P1-4 测到插件每步约 250 µs 的 context 切换开销，目前用 primary-context shim 过渡 | `OpenMM-Het/README.md`、`openmm_kokkos/CLAUDE.md` | 读过；**未复跑** |
| F11 | L-IPS 2.5（README 标 v2.6）：CWLD = 局部密度驱动的隐式电荷响应，对比 PME 固定电荷与 AMOEBA；生产路径是自写的 OpenMM CUDA 插件 `openmm-localcwld` | `/home/ruigengji/L-IPS/2.5/README.md` | 只读了前 60 行 |
| F12 | EET：在编译阶段给反应中心 A 周围 6 Å 内完整残基（B6）生成多构象修正电荷（ET-L0），每个化学片段内修正量总和为 0，外围 C 保持原力场和 PME；设计稿写明 A 与环境 MM 的静电耦合"只能计算一次"，6 Å 不是 PME cutoff 也不是 QM/MM 嵌入截断；A 可以是 QM/MM、ML/MM 或其他反应模型。仓库自带 `units.py`、`provenance.py`、`validation.py`（零补丁等价、能量/力对比）、编译器和 manifest | `/home/ruigengji/EET/README.md`、设计稿 §1–§4.2 | README 全文、设计稿前 120 行（共 573 行）读过 |
| F13 | MDIR roadmap：M1 已发布 0.1.0（2026-10-02），M2b 可微模拟、M3 ML 势、M4 分布式在做；alchemical 去耦 + dU/dλ + MBAR 已完成，PLUMED 桥接排在下一步，自定义 OpenMM 式力在做，导入 OpenMM `System` 在计划中；**没有提到**插件、ML/MM、隐式溶剂/PB、QM/MM、对用户提供模块的验证 | `vv137/mdir` `docs/roadmap.md` | 查过（WebFetch 摘要，不是逐字全文） |
| F14 | 现有"接插件"的机制：OpenMM C++ 插件接口（CWLD 用的就是它）、GROMACS MDModules / IForceProvider（NNPot、Colvars）、ScaFaCoS（多种长程静电算法统一接口）、PLUMED（CV/偏置力，多引擎）、metatomic（ML 模型多引擎通用）。检索中没找到对插件做语义声明检查、重复计算审计或可替换性管理的框架 | 网页检索摘要（2026-11-02） | 只看了检索摘要；"没找到"不等于不存在 |
| F15 | ML/MM 重复计算是有记录的真实问题：`t-0hmura/mlmm_toolkit` issue #18（ML–MM 静电被算两次）；GROMACS + metatomic 的 ML/MM 文档写明跨边界键合项会被重复计算、导致能量漂移 | 网页检索摘要 | 只看了检索摘要，原文**未读** |
| F16 | 各项目各自实现了同一套底层：EET（单位、溯源、验证、编译器、manifest）、HamiltonianIR（单位层、指纹、验证规则、证据报告）、JAXPBSA（sha256 固定产物、对照 `MMPBSA.py`）、L-IPS（构建记录 SHA-256、`run.json` 运行契约）、MOLINK（模块契约、调度 IR） | F8、F9、F11、F12 的来源文件，以及本仓库 | 读过上述文件；没有逐一比较实现细节 |

---

## 3. 用户已经否定的 Claude 的理解

下面两种说法 Claude 在对话里提过，用户都回答"不是"。不要再按它们设计：

1. "HamiltonianIR 只保留 HIR（物理语义）和验证引擎，MIR/LIR、kernel、后端交给 MOLINK + Kokkos。"用户回答见 1.3 的"我想让HamiltonianIR 负责重编译 逻辑"。
2. "HamiltonianIR 从每一项在 H 里的角色推出调度决策，MOLINK 只按计划执行。"用户回答"不是啊"，并贴出了 1.4 的架构图。
3. "插件是 PLUMED（挂 CV / 偏置力）或 metatomic（挂 ML 势）那一类。"用户纠正为"类似于 jaxpbsa 这种抽象插件 … 不是 plumed 那种 玩意儿"（见 1.6）：插件是各项目的算法级新算法，交付文档写清楚它算什么。

HamiltonianIR 和 MOLINK 的确切分工，用户还没有用原话定下来，见 4.6。

---

## 未确认（Claude 推断）

> 以下是 Claude 的整理和建议，全部未经用户确认。要升成正文，先把原文给用户看，等用户说"加"。

### 4.1 和 MDIR 的定位对比

| | MDIR | HamiltonianIR（按 1.4、1.5） |
|---|---|---|
| 谁写物理 | 引擎开发者，在 dialect 里写好的标准势函数 | 领域研究者（生物学家、学生、AI），写出来的东西五花八门 |
| 核心价值 | 把通用 MD 编译得快 | 把各种"奇怪的东西"装进同一个底盘，并检查实际跑的就是声明的物理 |
| 和现有引擎的关系 | 另起一个 MLIR 引擎 | 不替换 OpenMM，往下编译到 OpenMM / CUDA / JAX |
| 主要风险 | 性能 | 语义错误：单位、重复计算、λ 用错、悄悄换了哈密顿量、跨后端不一致 |

撞上的部分：v0.1 设计稿 §0 的三层 IR 编译流水线，和 §10.1 的主张 1、3。

### 4.2 插件准入：一个算法怎么"吃进去"（对应 1.5）

1. 作者交代码（torch / JAX / numpy / C 都行）和一份短声明：输入（坐标、盒子、λ、原子选择）；输出（能量 / 力 / 观测量）；单位；在 H 里的角色（进动力学 / 只做重加权 / 只观测）；可微性；有没有历史状态（比如 MetaD 的 hills）。
2. 静态检查，不跑代码：单位、原子选择、和已有的项有没有重复计算、λ 命名空间。
3. 把代码当黑盒做行为检查（物理 oracle）：有限差分验证 F = −∇U，平移不变性，同样输入得同样输出，有外部参考就对照；不一致就定位到具体项，并缩成最小复现。
4. 编译、接入后端。
5. 声明缺字段或者检查不过，就明确拒绝，不悄悄回退或近似。

声明省不掉：语义没法从烂代码里自动推出来。一个可以考虑的想法：让 AI 根据代码起草声明，再由 oracle 检查声明对不对（没验证过）。

### 4.3 可踢走（对应 1.5 的"我没办法踢走 （不行）"）

1. 核心和其他插件只依赖"项的声明"，不 import 具体插件。
2. 每个声明配的 oracle 和对照数据由平台保管，不归插件作者；新实现跑过同一套检查就能顶替，还能拿旧实现做差分对照。
3. OpenMM / CUDA / torch 一升级，就重跑所有插件的检查。挂掉的插件是自动停用还是只报告，**需要用户决定**（这是一道门）。
4. 踢走不等于抹掉：旧结果记下当时用的插件和版本，被踢的插件冻结归档，旧结果仍可复现。

### 4.4 预印本

- 一句话主张草案：*A Hamiltonian-level chassis that admits heterogeneous, user-written physics — ML corrections, CV biases, implicit-solvent terms, alchemical schedules — compiles it onto existing engines, and verifies that what runs is what was declared.*
- 不主张"第一个分子哈密顿量 IR / 编译器"。MDIR 引用为 concurrent independent work，按时间如实交代（F1：对方 09-29 建仓；F6：本项目 10-26 开工）。
- 案例用 JAXPBSA（F9）：它有外部 oracle（`MMPBSA.py`），有手工逐项定位到 δG_L 的过程，1YCR 上还有 −2.9% 没分解开，可以作为自动定位的演示对象。
- 时间压力：MDIR 的 ML 势在推进，JAX adapter 在计划中（F3），alchemical PR 存在（F4，未核实），而且它今天还在提交（F1）。

### 4.5 和 v0.1 设计稿可能冲突的地方

- v0.1 的 WP7 把 alchemical、ML/MM 列为"独立扩展包，不得成为 M0–M2 阻塞条件"；而 1.1 的 H 公式把 U_MM(q;λ) 和 ΔU_ML(q;λ) 放在核心。
- v0.1 §7.1 的编译缓存用"语义 IR 哈希 + pass 配置 + 后端版本"做 key。复杂插件接入以后，hash 判定容易两头出错：hash 变了但物理没变，就白白重编译；外部模块权重换了但 hash 没变，就该编不编。建议改成逐项比较语义字段，由插件在声明里写明"哪些变化必须重编译"。需要用户决定。

### 4.6 还没定的问题

1. HamiltonianIR 和 MOLINK 的边界：调度决策归谁？MOLINK 自己已经有"调度 IR + legality"。见第 3 节，Claude 的两种理解都被否定了。
2. H 里的 ΔU_ML 进不进动力学（提供力），还是只用于重加权或端点能量（E3D 现行设计是后者）？Claude 的看法是，这应该做成每一项都要声明的字段，而不是全局约定。
3. HamiltonianIR 要不要并入 MOLINK（F8 的合并清单里没有它）。

### 4.7 共同底座（对应 1.6）

**为什么需要。** 用户的各个项目都在重复实现同一套底层（F16）：单位、电荷归属、溯源、验证、怎么接进 OpenMM。每家做法不同，项目一多就互相接不上，也没法统一设计。共同底座把这些抽出来只做一次。新项目只写算法和交付文档，其余交给底座。

**插件是什么。** 各项目的算法级新算法：可能是一整个求解器（JAXPBSA 的 PB），可能是换掉一个物理项的新模型（CWLD 换掉 PME 的固定电荷静电，F11），也可能是编译期改参数（EET 改 B6 电荷，F12）。交付文档写清楚它算什么。所以 4.2 里的"声明"直接取自交付文档，不需要从代码里推断。

**底座做三件事。**
1. 塞进去：按交付文档接成 H 里的一项、一个电荷提供者，或一个观测量，编译到后端运行。
2. 验证：检查实际运行的结果和交付文档声明的一致（4.2 的静态检查 + 黑盒 oracle）。
3. 拔出来：不需要或无人维护时干净摘掉，不影响其他项和旧结果的复现（4.3）。

**QM/MM/ML 哈密顿量不统一的地方。** 这些都应该做成每一项必须声明的字段，接入时检查冲突：
- 能量零点：QM 总电子能量、MM 相对能量、ML 拟合的原子化能或扣过参考的能量；
- 单位：Hartree/Bohr、kJ/mol/nm、eV/Å；
- 耦合方式：减法式和加法式，混用会重复计算或漏算（F15）；
- 嵌入方式：机械、静电、极化，决定耦合项由谁计算；
- 边界处理：link atom、电荷重分配、跨边界键合项归谁；
- λ 的作用范围：只缩放 MM 项，还是也缩放 ML 修正；
- **电荷来源**：MM 固定电荷、EET 编译期修正电荷、CWLD 响应电荷、QM 电荷、ML 预测电荷。要声明谁提供电荷、谁用这些电荷计算哪部分静电。EET 设计稿里的"A 与环境静电耦合只能计算一次"就是这条规则的一个实例。

**和 MDIR 的区别（对应 1.6"看起来一样 但是不太一样就在这里"）。** MDIR 的物理是标准、统一的，要解决的是编译得快；HamiltonianIR 面对的物理本身不统一，要解决的是异构物理怎么声明、组合、验证、替换。MDIR 路线图里没有插件验证、ML/MM、PB、QM/MM（F13）。

**可主张的创新（候选）。** 以交付文档为声明、能自动验证、可替换的算法插件底盘。"能接插件"本身不新（F14），新在"验"和"可替换"。写进预印本之前，需要专门针对这一点再做一次 prior-art 检索。

**预印本案例（候选）。** 用户自己的项目就是第一批真实插件：JAXPBSA（观测量，不是 H 的一项）、CWLD（替换静电模型）、EET（电荷提供者）。它们是独立开发的，各有交付文档，而且彼此在"电荷 / 静电归谁"上会真正碰到一起。

**分工（待定）。** HamiltonianIR 负责物理语义层（声明、检查、塞拔），MOLINK + Kokkos 负责执行和调度。确切边界仍以 4.6 第 1 条为准，用户还没定。
