# ADR 草稿:MOLINK / HamiltonianIR / KERNELCRAFT 三层分工(2026-11-16)

> **状态:三层分工方向已获用户确认(2026-11-17,"叙事级的大改点 我同意 改");§4 待定项(正式接口、调度权归属、身份判断方式)仍待定。** 正文只写用户原话、按原话整理的分工与实测;Claude 的推断全部在末节"未确认"。

## 必读

| 文件 | 为什么读 |
|---|---|
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md` §3.2–§4、§5.1、§6、§8 | HamiltonianIR 自己定的插件类别、组合语义(含 QM/MM)、与 MOLINK 的边界、身份与重验、插件生命周期 |
| `docs/KERNELCRAFT_DESIGN_SUITE.md` §2 | 已有的分层图 |

## 1. 用户原话(2026-11-16,逐字,按时间)

1. "HamiltonianIR 这个项目现在存在 性有问题我想要合并进来"
2. "作为 KERNELCRAFT（如何安排项目） + HamiltonianIR（验证能不能合并项目） + molink 一个 共同项目的 底座  （这样 不就是能写文章好听一点吗 ）"
3. " molink 作为覆盖所有人的大底   然后  你看 是不是  俩重叠的 都 依molink （因为咱这边有项目 是它合并过来的"
4. (关于 HamiltonianIR 改库仑常数)"的 原因是 因为openmm 是哪个数字。。。"
5. (关于 openmm-kokkos 冒烟测试里的旧常数)"这个弱小的数值基本上 影响 小到10^-7 左右所以不需要"
6. "我们现在这个是什么呢 HamiltonianIR 属于接进来了 杂七杂八算法 看看 是不是 符合 Hamiltonian  的  （你看看是不是这样？ ） （大部分 你像mlp 合并啥啊）  然后 molink 的 底座是核心 KERNELCRAFT 决定怎么合"
7. "补 至少要有一个真实算法完整走一遍：先过 HamiltonianIR 准入👉 属于完全 新的算法 比如 jaxpbsa    然后不用了我就可以拆了 （这是molink 和 HamiltonianIR 共同支持的 是吧"
8. "你说我mlp 需要过什么HamiltonianIR呢"
9. "你看看 HamiltonianIR的 自己的边界  是干嘛的   是吧 然后我们 整体要搞起来   对的（但是 怎么说好呢 就查一次+ 我说的 搞一个 奇怪的 类似插件库的东西？"
10. "HamiltonianIR 类似插件管理软件？ 大概这样  包括qmmm 是否合理 他也要管理的"
11. "是的"(对"要我把今天定下的这些写进 ADR 草稿吗?")

更早:2026-11-13 "他俩直接合并到一个项目了  就没有主从了 就是 其中一部分模块了"(KERNELCRAFT);2026-11-02 "算法这个样子 你塞进去 你拔出来"(HamiltonianIR `DESIGN_DISCUSSION_2026-11-02.md` §1 记录)。

## 2. 分工(按用户原话整理)

| 部分 | 用户的说法(原话编号) | 位置 |
|---|---|---|
| **MOLINK** | "覆盖所有人的大底"(3);"底座是核心"(6) | `molink/`、`runtime/`、契约 `docs/CONTRACT_v0.2.md` |
| **HamiltonianIR** | "验证能不能合并"(2);接进来的"杂七杂八算法 看看 是不是 符合 Hamiltonian 的"(6);"类似插件管理软件"、"qmmm 是否合理 他也要管理的"(10);"就查一次+ … 类似插件库的东西"(9) | `physics/hamiltonianir/`(2026-11-16 并入,原仓冻结) |
| **KERNELCRAFT** | "如何安排"(2);"决定怎么合"(6) | `compiler/kernelcraft/` |

**第一条端到端例子**(原话 7):一个"完全 新的算法 比如 jaxpbsa",先过 HamiltonianIR 准入,接入运行,"不用了我就可以拆了"。

## 3. 实测事实

- 库仑常数:OpenMM 8.5.2(`openmm_dev`)与 8.6.1(`openmm_8.6_dev`)Reference 平台,两个单位电荷相距 1 nm 的能量都是 **138.93545764438198** kJ/mol,
  与 HamiltonianIR 11-16 起用的值相同;旧值 138.935456 相对差 1.2e-8(2026-11-16,kasuga01)。`projects/openmm-kokkos/tests/toolchain_smoke.cpp:46` 的旧值按原话 5 不改。
- HamiltonianIR 并入后在新位置全套 244 passed(`projects/README.md`)。

## 4. 待用户决定

1. "未确认"里哪些升进正文。
2. HamiltonianIR ↔ MOLINK 的正式接口与最终调度权(HamiltonianIR `PROJECT_DESIGN.md` §5.1、§12;11-13 mock 探针 `experiments/2026-11-13_molink_boundary_probe/`)。
3. 插件库的身份判断方式(见"未确认"第 4 条)。

## 未确认(Claude 推断)

依据:HamiltonianIR `PROJECT_DESIGN.md` 与 `src/hamiltonianir/plugins/*.py`、`tolerance_policies/plugin_oracle_v1.json`(2026-11-16 读);MOLINK 侧 `molink/*.py` 只读了模块说明,未逐函数核对。

### 1. 三层各回答什么

| 层 | 回答的问题 | IR | 检查 |
|---|---|---|---|
| HamiltonianIR | 物理上能不能合:声明是否自洽、组合是否重复/遗漏、实现是否等于声明;插件准入、重验、退出 | HIR(哈密顿量的项、单位、λ) | `validation/`;插件准入:声明 → 静态审计 → 黑盒执行检查 |
| MOLINK | 谁、何时、在哪个进程跑;怎么接入;资源 | 调度 IR `molink/ir.py`(Task / Edge / Buffer) | `molink/legality.py`:读写依赖边、副作用串行、声明不全降 opaque |
| KERNELCRAFT | step 内在 GPU 上怎么合 | step IR L1–L4 | `analysis/fusion.py` FL-1…FL-4、cost model |

- `molink/ir.py` / `legality.py` 与 HamiltonianIR 的 `hir/` / `validation/` 名字相近、管的事不同,不是重复实现,两边都留。
- 约定:物理常数以 OpenMM 为准(第 3 节实测);命名、目录、manifest 格式、错误码前缀以 MOLINK 为准(由原话 3 推出)。

### 2. "查一次 + 插件库"对应 HamiltonianIR 设计稿的哪部分

- **查一次** = `PROJECT_DESIGN.md` §6:准入一次、结果连同身份存下;只有身份变了才重查。身份五类:物理定义、算法实现(代码 / 权重 / 依赖)、编译条件、验证适用域、动态输入(只求值不重新准入)。
  现状:准入时效门只比"声明 + 体系",代码、权重、依赖未绑进身份。
- **插件库** = §8 生命周期:声明 → 准入 → 组合 → 执行 → 变化检测 → 重验 → 替换或退出 → 历史重放;拆掉时保留旧声明、实现身份与证据。
  现状:注册、依赖升级重验、归档未实现(其 R4)。**(用户 2026-11-16 指出积压第 11 条——HamiltonianIR 注册表 / mixed 阈值——为错误记忆;此句同源,实际状态未核实。)**§6 写明"初期按单个真实案例需要实现，不预建通用构建或包管理系统"→ 插件库先只为第一条例子做。
- **整体**:插件库是"塞进去、拔出来"的地方;HamiltonianIR 守库门(准入、重验、退出);MOLINK 只运行已准入的;KERNELCRAFT 决定怎么在 GPU 上合。

### 3. QM/MM 归 HamiltonianIR 管什么

- **能查(组合是否自洽)**:减法式 `U_MM(all) + U_QM(A) − U_MM(A)` 的有意抵消与重复计数要能区分(设计稿 §4);嵌入方式、link atom 处边界项归属、QM 区电荷的来源与消费者(§3.3);
  能量零点与单位(QM 为 Hartree 绝对能量,MM 为 kJ/mol 任意零点;只用力时无影响,λ / 自由能时必须对齐);力与能量梯度一致、边界项的力不遗漏。
- **不查(科学选择)**:QM 区大小、泛函等。设计稿 §3.3:"任意代码中的物理含义仍由算法作者明确交付。"
- **现状做不到**:插件只有 `energy_term` 一种形状,表达不了"减去 `U_MM(A)`";重复计数审计只查静电与原生 `coulomb_direct`;嵌入、link atom、电荷提供者无契约(§3.2 "专门契约待设计")。

### 4. 插件库的身份判断

HamiltonianIR 设计稿 §6 用 hash 做身份与依赖匹配。Claude 的规矩不用 hash 判断能否复用(曾因 hash 判断缓存使 17 个 run 的预平衡失效);若由 Claude 写插件库,身份按字段逐项比较
(同契约 §3.8、openmm-ES `identity.json`)。这只约束 Claude,HamiltonianIR 现有写法不改;两种做法怎么统一由用户定。

### 5. 第一条例子 JAXPBSA 现在卡在哪

- MOLINK 侧已通(observer PoC):挂 `sim.reporters` 即接入,`close()` 后不再挂即拆;observer 不写回动力学,拆掉不影响 MD;JAXPBSA 原代码未改。
- HamiltonianIR 侧:声明能表达(`role_in_hamiltonian: observable`、`provides_forces: false`、`differentiability: none`);但
  (a) ~~黑盒检查的平移不变阈值是相对 1e-10,JAXPBSA 网格固定在空间里("网格不动、只动坐标"),平移后离散化变化,大概率过不了——observable 需要另定判据;~~ **2026-11-18 实测否定**:JAXPBSA 每帧质心归位到网格中心,平移后能量字段逐位不变(`experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md`);
  (b) 插件只能返回一个能量(或能量 + 力),JAXPBSA 每帧 20 列,装不下;
  (c) 没有注册表 / 停用动作,"拆"现在只是求值时不传入。以上读代码推出,未运行。

### 6. MLP 要过的 HamiltonianIR 与缺口

- 要过:声明(`dynamics`、`provides_forces: true`、`analytic`、`selection_atoms`、`displaces_terms`、`energy_channel`、参数单位)→ 静态审计(引用、名字冲突、λ 命名空间、单位、
  `displaced_terms_exist`、`electrostatics_single_count`)→ 黑盒(逐位确定、有限、力 vs 5 点 FD ≤ 1e-6、平移相对 1e-10、最小镜像)。
- 缺口:(1) 阈值在 float64 演示插件上标定(policy 自注"第一个外部插件进来时重标定"),fp32 MLP 过不了平移 1e-10,FD 噪声大;(2) GPU MLP 常用 atomic 累加,不一定逐位确定;
  (3) `energy_channel` 只能填一个,MLP 一次替换键项 + LJ + 区域静电,写 `custom` 不做重复计数审计,键项 / LJ 只查"被替换项存在"不查"漏替换";(4) 无零点检查;
  (5) ML/MM 耦合方式无处声明;(6) 插件只在 NumPy 参考后端求值,MLP 实际跑在 OpenMM / JAX 时"跑的就是声明的"未覆盖。以上读代码推出,未运行。
