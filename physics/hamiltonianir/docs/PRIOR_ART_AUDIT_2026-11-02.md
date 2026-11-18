# Prior-art 审计：HamiltonianIR 方向（2026-11-02）

> **2026-11-13 补充**：本轮定位审阅访问官方资料，确认 OpenFF Interchange
> 已有带物理表达和单位参数的自定义相互作用插件，并能修改 OpenMM 体系：
> [官方插件文档](https://docs.openforcefield.org/projects/interchange/en/stable/using/plugins.html)。
> 因此“物理插件 + 声明/单位 + 引擎导出”已有直接相关工作。当前候选主张及待补审计
> 见 [整体设计 §11](PROJECT_DESIGN.md#11-研究主张与相关工作)。下文为 11-02 历史审计，
> 其中“检索中没找到”的表述保留其当时范围，不作为当前新颖性结论。

> 对应设计稿 `docs/RESEARCH_AND_IMPLEMENTATION_PLAN.md` §1.3（立项前做 prior-art 审计）。
> 方法：网页检索，并阅读开源仓库的文档页面。**没有读论文全文，也没有运行任何第三方代码**；下面写到的对方的数字和能力都是对方自己报告的。
> 审计对象是设计稿 §0 / §10.1 的三条候选主张，不涉及本仓库代码质量（代码质量见 `docs/ACCEPTANCE_REVIEW_2026-10-26.md`）。

## 结论

设计稿 §10.1 有三条候选主张，逐条看：

| # | 设计稿主张 | 已有工作 | 判断 |
|---|---|---|---|
| 1 | 分离物理语义 / 计算图 / 执行图的分子哈密顿量 IR | MDIR、P4IRS、PPMD、OpenMM Custom*Force + Lepton | **已被占据**，且 MDIR 的完成度远高于本仓库 |
| 2 | 能跨后端执行并归约物理语义错误的验证机制 | 跨引擎对照：InterMol/ParmEd、OpenFF Interchange、MDIR validation.md；**自动定位和归约：检索中没有找到** | 跨后端对照已有；自动定位 + 最小化**可能有空白** |
| 3 | 在受限模型中演示合法优化、诊断收益和开销 | MDIR principles.md（pass 前提条件写进 IR 并检查，unknown 一律拒绝）；PL 领域对浮点优化做 translation validation 的工作 | MD 领域的思路已被 MDIR 采用；形式化那一侧属于 PL 社区 |

## 1. 直接竞品：MDIR（vv137/mdir）

- 基于 MLIR 的 MD 编译器。势函数、积分器、约束、耦合都用 MD dialect 表达，在 IR 上求导、融合、降级到 OpenMP 和 NVIDIA GPU。MIT 许可，v0.2.1。
- 仓库页面显示 2198 个 commit，最近一次在 2026-11-01，仍在活跃开发。白皮书《MDIR: A Compiler for Molecular Dynamics》（Minsoo Kim，2026-10），放在仓库 `docs/paper/`。仓库 0 star。
- 已支持（自述）：读入 Amber/GROMACS/CHARMM 输入；键合项（含 CMAP、Urey–Bradley）、LJ（色散校正、CHARMM force switch）、PME、SHAKE/SETTLE、虚位点、恒温器和恒压器；ML 势在做（metatomic、PaiNN）；PR #10 加了 alchemical 去耦、softcore、dH/dλ、MBAR 能量。
- `docs/principles.md`（2026-09-30）的原则和本设计稿 §2.1 高度重合：
  - pass 只能依赖 IR 自己声明的事实；
  - 每个变换要写出前提条件，并在 IR 层检查；
  - "`Unknown` never means true, zero, initialized, fresh, or independent"；
  - 前提条件不明就拒绝执行，并给出 unsupported-contract 诊断；
  - 每个优化都有开关，测试比较开和关的结果。
- `docs/validation.md`（自述）：
  - 逐项和 GROMACS 2026.3 对照（Amber、CHARMM27、OPLS-AA、GROMOS 力场），多数项吻合到 1e-6 至 1e-5；
  - 和 AmberTools/sander、OpenMM 对照；
  - 做了系综检验（动能分布的 KS 检验，密度和压缩率与 GROMACS 对照）；
  - 对照中找到并修复过真 bug（刚性组 NPT 守恒量漂移、improper 原子顺序）。
- 性能（自述）：单卡 RTX 4090、混合精度，跑 Amber GPU benchmark（23k 到 1.07M 原子），并与 pmemd.cuda、GROMACS 对比。
- `docs/debugging.md` **没有** fuzzing、缺陷注入、自动定位、delta debugging；只有 `mdir bug-report` 打包和人工诊断工具。

## 2. 其他 IR / DSL / 代码生成

- **P4IRS**（Machado, Eitzinger, Köstler, IJHPCA 2025, doi:10.1177/10943420251405928）：面向粒子模拟（MD、DEM）的 IR 和编译器，目标是高性能、可移植。
- **PPMD**（Saunders et al., Comput. Phys. Commun. 2018）：MD 的 DSL 和代码生成，主打关注点分离。
- **tinyMD**（AnyDSL，J. Comput. Sci. 2021）：用部分求值把 MD 映射到异构硬件。
- **OpenMM**：Custom*Force 的表达式先符号求导，再在运行时生成 GPU 代码（Lepton）。"写能量表达式、自动出力、跨平台生成代码"这一条早已成熟。

## 3. 可微后端

- **DMFF**（deepmodeling，JCTC 2022）：前端用 OpenMM 解析，后端用 JAX，力和参数梯度都靠 autograd。
- **timemachine**：可微 MD 和力场引擎（CUDA），支持 softcore 插值的非键作用，可对力场参数求导。
- **JAX-MD**、**Molly.jl**：可微 MD；Molly.jl 的 alchemical PR 和 OpenFE 逐 λ 对照能量和力，在对照中发现 softcore 定义不一致。

## 4. 跨引擎一致性和可复现性（"痛点确实存在"的证据）

- Shirts et al., "Lessons learned from comparing molecular dynamics engines on the SAMPL5 dataset"（JCAMD 2017）：用 InterMol/ParmEd 自动转换到 5 个引擎，参数选得合理时各能量项一致到 0.1% 以内；坐标精度、库仑常数会影响一致性。
- Loeffler et al., JCTC 14, 5567 (2018)：AMBER/CHARMM/GROMACS/SOMD 的相对水合自由能能对到约 0.2 kcal/mol，但要"considerable attention to detail"和各软件专门的协议，**找不到通用协议**。
- OpenFF Interchange：有 OpenMM/GROMACS/Amber/LAMMPS 单点能量驱动和跨引擎对照表；issue 里记录过 vdW 切换在 Amber 与另两个引擎之间不一致、LAMMPS 键合项不一致等问题。
- 这些工作的共同点：对照靠人工搭建，找出差异要人去读，**检索中没有发现能自动把差异定位到具体项或参数、并缩成最小复现的工具**。

## 5. 形式化验证一侧（PL 领域）

- 浮点优化的形式化验证：CakeML 的 RealCake（ECOOP 2022），以及一篇用 translation validation 处理科学计算 fast-math 的工作（arXiv 2509.09019）；Necula (PLDI 2000)、Leroy 是 translation validation 的经典工作。
- 检索中**没有**找到针对物理模拟 DSL 的验证编译器。但这条线需要 Coq 等形式化功底，不在本课题组的主场。

## 未确认（Claude 推断）

- 设计稿的整体路线（HIR/MIR/LIR + 多后端 + kernel 优化，见 §0、§3 WP3/WP5/WP6）现在和 MDIR 正面重叠，而 MDIR 已有真实力场、PME、GPU 性能和系综验证。继续这条路线，主张 1 和 3 很难做出可发表的差异。
- 第 4 节显示的痛点（跨引擎、跨软件的 FEP 设置不一致，只能人工排查），加上主张 2 中"自动定位 + 最小化"在检索里没找到，可能构成一个更窄但站得住的方向：**对两套声称是同一哈密顿量的 MD/FEP 设置，自动做逐项语义 diff、定位到项和参数、并缩成最小复现**。这个方向不需要自己的 IR 编译器，而是以 OpenMM/GROMACS/Interchange 为输入的诊断工具。
- 以上空白判断只基于几次检索，不等于"不存在"。要升级为论文主张，还要查 openmmtools 的 alchemy 测试、OpenFE/perses 的验证工具、GROMACS 回归测试框架，并读 MDIR 白皮书的 correctness 和 related-work 两章。

## 来源

- MDIR: https://github.com/vv137/mdir （principles.md、validation.md、debugging.md、prior-art.md、pme-semantic-transform.md、docs/paper/README.md）
- P4IRS: https://lammps.org/abstracts/abstract.39163.html
- PPMD: https://www.sciencedirect.com/science/article/abs/pii/S0010465517303892
- tinyMD: https://arxiv.org/pdf/2009.07400
- DMFF: https://docs.deepmodeling.com/projects/dmff/en/stable/dev_guide/arch/
- timemachine: https://github.com/ljmartin/timemachine
- Molly.jl alchemical PR: https://github.com/JuliaMolSim/Molly.jl/pull/288
- Shirts SAMPL5: https://www.biorxiv.org/content/10.1101/077248v1
- Loeffler 2018: https://chemrxiv.org/engage/chemrxiv/article-details/60c73e15bdbb8900d0a37d7a
- OpenFF Interchange drivers: https://openff-interchange.readthedocs.io/en/latest/_autosummary/openff.interchange.drivers.html ；vdW issue: https://github.com/openforcefield/openff-interchange/issues/470
- RealCake: https://drops.dagstuhl.de/storage/00lipics/lipics-vol222-ecoop2022/LIPIcs.ECOOP.2022.1/LIPIcs.ECOOP.2022.1.pdf ；fast-math TV: https://arxiv.org/pdf/2509.09019
