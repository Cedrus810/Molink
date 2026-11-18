# HamiltonianIR 合并交接：全部项目逻辑（2026-11-16）

> 起因：用户 2026-11-16 原话："来 你要 handoff 全部项目逻辑 我们项目要整体合并了"。
> **合并目标：MOLINK**（用户 2026-11-16 对"是合并进 MOLINK 吗？"的回答："是的"）。
> 本文把 HamiltonianIR 的定位、架构、契约、验证、现状和未决事项集中写在一处，供合并时使用。**本文不执行任何合并操作**，没有移动、复制或删除文件，也没有做任何 git 操作。
> 状态截至 2026-11-16：kasuga01 上全套测试 **244 passed**（`JAX_PLATFORMS=cpu .../openmm_dev/bin/python -m pytest -q -p no:cacheprovider`，当天实跑）。

## 必读（开工前全部读完）

| 文件 | 为什么要读 |
|---|---|
| `docs/PROJECT_DESIGN.md` | 当前整体设计入口（v0.2，11-13）：定位、组合语义、目标架构、R1–R4 Gate、未决事项 |
| `docs/semantics.md` | 当前可执行契约：单位、常数、λ、精度声明（§2a）、导入体系（§2b）、错误码（§5）、插件准入与求值（§7/§7a） |
| `docs/architecture.md` | 已实现代码路径（11-13 版，不含本文 §7 的 ADR-005 导入，读时以本文补充） |
| `docs/adr/ADR-001` … `ADR-005` | 五个已接受的决策：零安装与只读环境、OpenMM 逐对适配器、FD 与容差校准纪律、插件准入协议、导入 OpenMM System |
| `docs/DESIGN_DISCUSSION_2026-11-02.md` | 用户关于定位的原话（§1）、事实表 F1–F16、被用户否定的理解（§3）——合并后设计不能违背这些 |
| `docs/PRIOR_ART_AUDIT_2026-11-02.md` | 和 MDIR 撞车的审计；论文定位的出发点 |
| `experiments/2026-11-13_molink_boundary_probe/FINDINGS.md` | 和 MOLINK 边界的唯一实跑探针（mock，非定案）——合并最相关 |
| `docs/HANDOFF_2026-11-02.md`、`HANDOFF_2026-11-10.md`、`HANDOFF_2026-11-13.md` | 各会话细节；用户规矩的来源（11-10 §1） |
| `docs/CONSTRUCTION_PLAN.md` §8 施工日志 | 每一批工作的结果与实测数字，按时间排列 |

---

## 0. 一句话

**HamiltonianIR 是面向异构分子模拟算法的物理语义编译与验证底座**（PROJECT_DESIGN §1）：各个项目的算法带着物理声明接进来，平台检查声明、检查组合是否冲突、验证实际运行的就是声明的物理，并且能替换、能拔出。

和 MDIR（vv137/mdir，MLIR 的 MD 编译器）外形相似，侧重点不同：MDIR 把标准力场的 MD 编译得快；本项目处理"物理本身不统一"（QM/MM/ML 的零点、单位、耦合方式、电荷来源各不相同，再加上各项目的新算法）时怎么声明、组合、验证、替换。

## 1. 用户原话（本窗口亲眼所见，逐字）

定位与目标（2026-11-02）：
- "我说白了 就是 很多项目的 很多新算法 （交付文档写的很清楚啊） 算法这个样子 你塞进去 你拔出来"
- "而且 你看嘛qm /mm/ml汉弥敦都不统一"
- "我说了我们俩项目看起来一样 但是不太一样就在这里"
- "我现在就是 我手头 这一大堆项目 要搞一个 巨大的共同底座  要不不好设计了（这下你理解了吧"

已做的决定：

| 日期 | 原话 | 落在哪里 |
|---|---|---|
| 11-02 | GPU 处理："… -》 这个 修了  （理论上openmm 都是 mix啊  因为gpu只有fp32" | GPU 平台按 mixed 声明，不拒绝（semantics §2a） |
| 11-02 | mixed 阈值（能量 2e-5、力 2e-4）："可以" | `tolerance_policies/m1_parity_mixed_v1.json` |
| 11-10 | "先把今天开 的这堆收一下 x" | 11-10 收尾（HANDOFF_2026-11-10 §9） |
| 11-10 | "openmm_dev  为准。" | 以当前 `openmm_dev` 为环境基准 |
| 11-16 | 接受 ADR-005："可以 做起来试试" | ADR-005 |
| 11-16 | 库仑常数："这个一定要改" | 全项目改为 138.93545764438198 |
| 11-16 | CPU 平台："对的 他是mix" | CPU 含原生非键项时声明 mixed |
| 11-16 | 合并目标（回答"是合并进 MOLINK 吗？"）："是的" | HamiltonianIR 整体并入 MOLINK |

更早的用户原话（"万物皆插件"、"防止 ambertools 那种爆炸"、架构图、H 公式等）由别的窗口逐字记录在 `DESIGN_DISCUSSION_2026-11-02.md` §1，本文不转抄。

---

## 2. 架构总览

三条已经实现的主路径，共用同一套 HIR、单位层和报告：

```text
(A) 原生模型
YAML/JSON (schema 0.1/0.2) --parse_doc--> PhysicalSystemDoc (frozen pydantic, extra=forbid)
   --PhysicalSystem.from_doc--> 规范单位、粒子规范序、选择解析
   --operators/*.bind_term--> BoundTerm（参数已换算为规范单位）
   --> NumPyReferenceInterpreter（参照） / OpenMMBackend / JAXBackend / build_mir+execute_mir
   --> EnergyReport（逐项能量、力、dU/dλ） --> ValidationRule --> 证据报告

(B) 插件（ADR-004）
PluginDoc 声明 + 体系 --> schema 检查 --> 静态检查（不执行代码） --> 黑盒 oracle（执行，当黑盒）
   --> AdmissionReport（admitted/rejected，错误码，可逐字节复现）
   --> evaluate_with_plugins（仅 NumPy）：时效门 → 移除被 displace 的原生项 → 原生 + 插件按固定次序累加

(C) 导入真实体系（ADR-005）
OpenMM System XML + 结构文件 --importers/openmm_system--> schema 0.2 文档 + 坐标 + 报告
   --> 走 (A) 的全部路径；OpenMM 后端把表算子映射回原生 Force
```

原则（设计稿 §2.1，贯穿全部代码）：物理语义先于执行细节；**不支持即报错**，绝不静默近似或回退；参考路径永久保留；所有变换可追溯；精度、常数、单位都是声明出来的，不是默认约定。

## 3. 模块地图（`src/hamiltonianir/`，约 6900 行）

| 目录 | 职责 | 关键文件 |
|---|---|---|
| `hir/` | 序列化 schema（唯一事实来源）、加载、核心对象 | `schema.py`（v0.1/v0.2）、`loader.py`、`core.py` |
| `units/` | pint 边界，规范单位 nm、kJ/mol、e、u、ps、K、rad | `canonical.py`、`registry.py` |
| `operators/` | 算子契约（参数、单位、表达式、可微性、假设）与绑定 | M0：`harmonic_bond`、`lj`、`coulomb`；ADR-005：`table.py` |
| `backends/numpy_ref/` | 参考解释器与内核（慢、可审计、固定累加序） | `interpreter.py`、`kernels.py`、`table_kernels.py` |
| `backends/openmm/` | OpenMM 适配：M0 走逐对 CustomBondForce，表算子走原生 Force；精度声明 | `adapter.py` |
| `backends/jax/` | 第二条可微路径（x64）、JIT、编译缓存；拒绝表算子 | `adapter.py`、`cache.py` |
| `backends/devices.py` | 设备枚举；多设备一律拒绝（HI-CAP-005） | |
| `mir/` | 计算图（PairKernel、LambdaMix、TableKernel、Accumulate）与按图执行 | `graph.py`、`execute.py` |
| `passes/` | pass 框架（前置条件、逐项数值门含 dU/dλ、provenance）、3 个安全 pass、`system_fingerprint`（v3） | `framework.py`、`safe.py` |
| `validation/` | 5 条规则、报告、缺陷注入、fuzzer、delta debugger | `rules.py`、`inject.py`、`fuzzing/`、`reducer/` |
| `derivatives/` | 5 点有限差分、带定义域边界的标量差分 | `finitediff.py` |
| `plugins/` | 插件声明、静态检查、黑盒 oracle、准入流水线、求值接入 | `schema.py`、`static_checks.py`、`oracle.py`、`admission.py`、`evaluation.py` |
| `importers/` | 外部引擎产物 → HIR 文档 | `openmm_system.py` |
| `runtime/` | 环境指纹、逐项 profiler、autotuner（先验门后计时，命中缓存重验） | `env.py`、`profiler.py`、`autotuner.py` |
| `serialization/` | 规范化与内容哈希（置换不变） | |
| `cli/` | `hamir` 六个命令：validate、inspect、admit、evaluate（含 `--plugin`）、check、reproduce | `main.py` |

仓库其他目录：`schemas/`（从 pydantic 导出，勿手改）、`tolerance_policies/`（7 个容差策略）、`evidence/`（证据包与历史备份）、`examples/`、`tests/`、`scripts/`（证据生成、schema 导出、环境指纹）、`experiments/`（各次实测与探针）、`benchmarks/`（只有测量基础设施，无性能主张）。

## 4. 语义契约要点（细节以 `semantics.md` 为准）

- **单位**：规范单位 nm、kJ/mol、e、u、ps、K、rad；计算全部用 float64；输入可以用别的单位，在加载或绑定时换算，量纲不符直接报错。
- **库仑常数**：138.93545764438198 kJ·nm/(mol·e²)（CODATA-2018，等于 OpenMM 8.5.2 实测值），2026-11-16 起生效；此前为 138.935456。导入的非键项还会把常数作为声明参数带进来。
- **力**：F = −∇U。**λ**：线性端点**能量**混合 U = (1−λ)U_A + λU_B，端点锁定 [0,1]。表算子不带 λ。
- **顺序**：粒子按 id 排成规范序，项按声明序计算，累加次序固定，所以逐项分解可以逐位复现。
- **schema 0.2**（ADR-005）：逐原子 σ/ε，逐项参数表，选择类型 `table_entries`。四个表算子照抄 OpenMM 公式，**含 ½ 因子**，而 M0 的 `harmonic_bond` 没有 ½，两者是不同算子。表算子只支持真空。
- **精度声明**（§2a）：
  - NumPy、JAX、OpenMM Reference 声明 float64；
  - OpenMM CPU：逐对 CustomBondForce 路径声明 float64，含原生非键项时声明 mixed；
  - CUDA/OpenCL 声明 mixed（`Precision=mixed`）；
  - 其他平台拒绝；
  - 每个后端只按自己声明的精度对应的容差比较。
- **错误码**（append-only，29 个）：`HI-SCH-*` schema，`HI-UNT-*` 单位，`HI-REF-*` 引用，`HI-SEM-*` 语义，`HI-CAP-*` 能力/拒绝，`HI-EVL-*` 求值，`HI-PLG-*` 插件。新增错误码必须在同一次改动里更新 semantics §5。

## 5. 验证与证据体系

| 层 | 内容 |
|---|---|
| 规则 | 单位一致、参数引用、F = −∇U（5 点 FD）、dU/dλ（端点用单侧差分）、平移不变；非有限值一律判 fail |
| 独立参照 | `tests/oracle.py`、`tests/oracle_tables.py`：零包内 import、纯标量循环 |
| 跨后端 | NumPy ↔ OpenMM ↔ JAX，按声明精度比较 |
| 缺陷 | 注入库 + fuzzer（100 个种子）+ 保失败归约的 delta debugger |
| pass 门 | 在给定 λ 和全部端点上，逐项比较能量、力、dU/dλ；provenance 区分"数值见证"和"结构论证" |
| 证据 | `scripts/make_*_evidence.py` 生成 `evidence/m0`–`m4`、`infra`、`summary.json`，无时间戳、可逐字节复现；2026-11-16 已按新常数重建 |

容差策略（全部经过实测校准，实测值写在各 json 里）：

| 策略 | 用途 | 阈值 |
|---|---|---|
| `force_fd_v1` | FD 验力 | 1e-6 |
| `m1_parity_v1` | OpenMM float64 | 1e-10 |
| `m1_parity_mixed_v1` | OpenMM mixed | 能量 2e-5、力 2e-4（只适用于 ≤16 粒子） |
| `m4_parity_v1` | JAX | 1e-9 |
| `autotune_gate_v1` | autotuner 门 | — |
| `plugin_oracle_v1` | 插件 oracle | 1e-6 |
| `import_parity_v1` | 导入体系对 OpenMM Reference | 1e-10 |

## 6. 插件底盘（P1 准入 + P2 求值，ADR-004）

- 声明（`PluginDoc`）取自交付文档，不从代码里推断。逐项声明 `role_in_hamiltonian`（dynamics / reweighting / observable）、energy_channel、displaces_terms、可微性。
- 静态检查：引用、名字占用、λ 命名空间、参数契约与单位、"静电只能算一次"审计。
- 黑盒 oracle：确定性、有限性、F = −∇U、平移不变、PBC 最小镜像不变。
- 求值：仅在 NumPy 参考后端进行；有时效门（声明或体系变了，旧的准入就失效）；displaces 的原生项整体替换；observable 只报告，不计入总量。
- 限制：只有 `energy_term` 一种形状；没有插件的 dU/dλ 契约；不支持有状态插件；没有沙箱；没有注册表和生命周期管理（P3）。

## 7. 导入真实体系（ADR-005，2026-11-16）

- 范围：HarmonicBond、HarmonicAngle、PeriodicTorsion，以及 NoCutoff 的 NonbondedForce（含 exceptions）；真空；忽略 CMMotionRemover；约束只记录。其余一律拒绝（HI-CAP-001）。
- 第一个真实体系：JAXPBSA 的 S4（1835 原子），只读复制到 `tests/corpus/external/jaxpbsa_s4/`，sha256 已核对。
- 结果：对 OpenMM Reference 逐力对照，能量 ≤ 1.03e-13、力 ≤ 6.6e-15，FD ≤ 1.6e-9；3 种注入缺陷全部被检出，5 种拒绝路径全部生效。
- 实测发现：
  - OpenMM CPU 的原生 NonbondedForce 不是 float64；
  - GPU mixed 在 S4 上，键的力残差到 2.1e-4，超出只为小体系标定的 mixed 阈值。

## 8. 和外部项目的关系

| 项目 | 关系 | 状态 |
|---|---|---|
| MOLINK | 候选执行运行时。11-13 的探针用一个边界工件 `molink_facing_contract.json` 传递已验证的物理事实，不写调度 | mock 消费端，正式接口与最终调度权**未定**（PROJECT_DESIGN §5.1、§12） |
| JAXPBSA | 候选首批插件（声明为观测量）；S4 体系已作为宿主体系接入 | 插件本身未接 |
| L-IPS（CWLD） | 候选插件：替换静电模型。**生产环境，只读** | 未接 |
| EET | 候选插件：编译期电荷提供者 | 未接 |
| MDIR | 外部并行工作，论文里互相引用为 concurrent work | — |

## 9. 环境与运行

- 环境：`/home/ruigengji/miniforge3/envs/openmm_dev`，**生产环境、只读**，不装不卸不升级。零安装：`pyproject` 里 `pythonpath=src`，CLI 用 `./hamir`。
- 常用命令（在仓库根目录运行）：

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
JAX_PLATFORMS=cpu $PY -m pytest -q -p no:cacheprovider      # 全套，约 1.5–2.5 分钟
$PY scripts/export_schema.py --check                         # schema 防漂移
$PY scripts/env_fingerprint.py && $PY scripts/make_m0_evidence.py \
  && $PY scripts/make_m1_m4_evidence.py && $PY scripts/make_infra_evidence.py   # 重建证据
./hamir validate examples/m0_demo.json                       # CLI 示例
```

- GPU 用例在没有 GPU 的节点上会被跳过（只有 Context 创建失败才 skip）；设 `HAMIR_REQUIRE_PLATFORMS=CUDA` 可以强制要求 GPU 用例真跑。

## 10. 合并时容易踩的坑（实际代码里的假设）

1. **路径锚点**：`tolerance_policies/` 等通过 `Path(__file__).parents[3]` 找仓库根目录。包被搬进别的仓库后，目录深度一变，所有容差文件和证据路径都会找不到。
2. **`hamir` 启动脚本**写死了 `openmm_dev` 解释器路径（可以用 `HAMIR_PYTHON` 覆盖）。
3. **测试依赖仓库根目录在 `sys.path` 上**：`tests.helpers`、`tests.oracle`、`tests.openmm_synthetic` 都按 `tests.*` 导入。
4. **schema 导出文件**名为 `schemas/physical-ir-v0.json`，但已经包含 v0.2 内容；有一条测试检查它和代码是否一致。
5. **指纹和缓存**：`FINGERPRINT_VERSION=3`。改动任何会进入编译闭包的物理量，都要升版本，否则缓存会串模型（A2 的教训）。
6. **证据包**：常数或物理一改就要重建证据；旧版本备份在 `evidence/archive-2026-10-26/`、`archive-2026-11-10/`。
7. **库仑常数**：其他项目里如果还在用 138.935456，和本项目、和 OpenMM 8.5.2 都差 1.2e-8。
8. **OpenMM 平台精度**：不要假设 CPU 是 float64。原生 NonbondedForce 在 CPU 上是 mixed。
9. **提交状态**：本窗口不跑 git，**提交状态未核实**。`.commit_drafts/2026-11-10_1448_four-batches.md` 写于 11-13 和 11-16 的改动之前，文件清单已经过时；11-10 交接记录用户说过"先不提交"。

## 11. 未决事项（都需要用户决定）

1. 合并的方式：目标已定为 MOLINK，但目录布局、整体搬还是拆到 MOLINK 的哪一层、原仓库是否冻结，都还没定。
2. HamiltonianIR 与 MOLINK 的正式接口、LIR/链接/调度职责、最终调度权（PROJECT_DESIGN §12 第 3 条；被用户否定过的两种理解见 DESIGN_DISCUSSION §3）。
3. 第一个真实插件选哪个，用法是什么（JAXPBSA / CWLD / EET）。
4. 大体系的 mixed 容差是否重新标定（S4 上 GPU 键力残差 2.1e-4 超出现有阈值）。
5. 插件依赖升级或重验失败后：自动停用、固定旧版本，还是只报告。
6. 新的插件类别（参数/电荷提供者、编译期变换、观测/后处理），复合量纲策略，有状态/随机插件的契约。
7. 何时提交、怎么拆 commit。

## 12. 已知限制（有意为之，扩张需要 ADR）

没有积分器、恒温器、轨迹和系综验证；没有 PME、cutoff、周期边界下的表算子；插件只在 NumPy 后端求值；oracle 在进程内执行，没有沙箱；没有插件注册表；JAX 不支持表算子；没有通用 LIR 和 kernel fusion；benchmark 只是测量基础设施，没有性能主张。

---

## 未确认（Claude 推断）

- **合并方式**（目标 MOLINK 已由用户确认）：`molink/CLAUDE.md`（F8）里，openmm_kokkos 的合并做法是"代码搬进 molink、拷贝快照、原项目照常/冻结"，快照放在 `projects/`。HamiltonianIR 可能沿用这个做法，但用户没有说，目录布局和原仓库是否冻结都未定。
- **合并后建议保留的边界**：HamiltonianIR 这一层负责物理声明、组合检查、验证和编译/重编译逻辑；运行时负责设备、流、驻留和执行顺序。这和 11-13 探针的切法一致，但正式接口要等用户定、并写 ADR。
- **合并时建议优先处理的**：第 10 节第 1 条（路径锚点）和第 3 条（测试导入方式）。目录结构一变，这两处最先坏，而且会表现为"找不到文件"，不像物理错误那样容易定位。
