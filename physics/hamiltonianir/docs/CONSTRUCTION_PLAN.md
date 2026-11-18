# HamiltonianIR 施工文档(Construction Plan)

> **版本**:v0.1 施工卡保留；状态与导航更新至 2026-11-13。
> **上游文档**:[PROJECT_DESIGN.md](PROJECT_DESIGN.md)(当前整体设计)；下文"计划"指原 v0.1 研究计划。
> **本文档角色**:执行层施工方案。计划回答"做什么、为什么、边界在哪",本文档回答"按什么顺序、用什么技术、怎么验收"。
> **当前状态**:M0–M4、基础设施、A1–A9 修复与插件 P1/P2 初版已实现。2026-11-10 完整回归与证据重建记录见 [当日 handoff §9](HANDOFF_2026-11-10.md#9-收尾记录2026-11-10-下午接手窗口追加)(219 passed)；2026-11-13 定向 72 passed。测试记录各有范围；真实插件后端接入与生命周期仍待完成。
> **优先级**(继承计划 §11):物理正确性 > 可复现性 > 可诊断性 > 性能 > 功能数量。

---

## 0. 施工总览

- **第一施工阶段 = M0(Interpreter)**,共 7 个批次、10 张任务卡(对应计划 §4.2 的 Issue #001–#010)。
- 进度单位是**批次与测试证据**,不用日期。每个批次结束必须全测试绿 + 简要施工报告(变更文件、测试命令、结果、已知问题),批间可随时暂停/审查。
- 批次内部顺序固定(依赖关系决定),批次之间串行;任何任务卡不得跳过验收标准。
- M0 完成后打包 `evidence/m0/` 过 Gate,然后才启动 M1(OpenMM adapter)。

```text
批次0 骨架 ─> 批次1 Schema+单位 ─> 批次2 HIR核心 ─> 批次3 算子+解释器
                                                        │
         批次6 Corpus+CLI+Demo+缺陷注入 <─ 批次5 序列化+验证规则 <─ 批次4 导数
                        │
                        v
                  批次7 M0 Gate 证据打包
```

---

## 1. 已锁定的环境与硬约束

### 1.1 环境(已实测确认,2026-10-26)

以下版本表是 10-26 历史快照。用户 11-10 已指定以当前 `openmm_dev` 为准；
当前基准指纹见 `reproducibility/manifest.json`，版本变化记录见当日 handoff §9。

**解释器**:`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python`(conda env `openmm_dev`,用户指定)

| 包 | 版本 | 用途 | 服务于 |
|---|---|---|---|
| python | 3.12.13 | 运行时 | 全部 |
| numpy | 2.4.6 | reference 后端 | M0 |
| scipy | 1.18.1 | 辅助(可选) | M0 |
| pydantic | 2.13.5 | IR schema 定义与校验 | M0 |
| pyyaml | 6.0.3 | YAML 输入解析 | M0 |
| pint | 0.25.3 | 量纲检查引擎 | M0 |
| click | 8.5.0 | `hamir` CLI | M0 |
| pytest | 9.1.1 | 单元/性质测试 | M0 |
| hypothesis | 6.170.9 | 性质测试 | M0 |
| openmm | 8.5.2 | 对照后端 | M1 |
| jax | 0.11.1 | 可微后端 | M4 |

未安装 `jsonschema`,**不需要补装**:schema 定义与校验全部走 pydantic,JSON Schema 由 `model_json_schema()` 导出落盘(见 D1)。

### 1.2 硬约束(用户规矩 + 环境事实,施工全程有效)

1. **`openmm_dev` 环境只读**:禁止 `pip install`、`conda install`、`pip install -e .` 等任何写入该环境的操作。它是其他项目的运行环境。
2. **零安装开发模式**:包以 `src/` 布局 + `PYTHONPATH` 方式运行,不做 editable 安装(见 §3.2)。若未来确需安装,方案是 `python -m venv --system-site-packages` 叠加薄 venv,届时先征得用户同意。
3. **不做任何 git 操作**:`git init`、commit、push 等一律等用户当次明确允许。版本控制暂以文件快照 + 本文档的批次记录代替。
4. **登录节点、无 GPU**:M0 全部计算为纯 CPU 小体系(≤100 粒子,毫秒级),登录节点直接跑。GPU 相关(性能基准、CUDA)属 M4 后期/M5,走 PBS 提交,本阶段不涉及。
5. **不触碰用户其他仓库**:不修改、不读取计划文档目录以外的任何项目。

---

## 2. 技术决策记录(ADR 摘要)

> D1–D9 保留初期施工决策；后续扩张及修订见 ADR、`semantics.md` 与 §8 日志。
> 例如 D9 的最初精度边界已增加 OpenMM GPU mixed 路径。新的语义改变仍需 ADR。

**D1 — Schema:pydantic v2 模型为唯一权威定义。**
HIR 的每个节点是 frozen pydantic 模型(`model_config = ConfigDict(frozen=True)`),自带类型校验、`model_dump_json()` 序列化和 `model_json_schema()` 导出。`schemas/physical-ir-v0.json` 由导出脚本生成并入库,单测断言"文件内容 == 模型导出"防止漂移。不引入手写 JSON Schema。理由:单一事实来源,校验与序列化不会分叉。

**D2 — 单位:pint 只在 API 边界,IR 内部存规范单位字符串。**
用户输入可带 pint Quantity,构造时完成量纲检查并转换为规范单位;冻结的 IR 对象内只存规范单位枚举字符串,不存 pint 对象(可序列化、可哈希、不出现在热路径)。规范单位制:**长度 nm、能量 kJ/mol、电荷 e、质量 u(amu)、时间 ps、温度 K**(与 OpenMM 原生单位一致,方便 M1 对照)。数值计算一律 float64 规范单位,不做运行时单位换算。

**D3 — Reference 解释器:纯 NumPy、float64、逐项分解。**
`backends/numpy_ref` 按 energy term 显式循环、term 内向量化,固定累加顺序;输出 `EnergyReport`(逐项 U、总 U、力 (N,3)、逐项 dU/dλ)。M0 不做任何缓存、不写任何向量化技巧,可审计性优先。

**D4 — 导数:手写解析梯度 + 量纲缩放中心差分互检。**
每个算子给出解析梯度和解析 dU/dλ;验证用中心差分,步长 `h_i = cbrt(eps_mach) * max(|q_i|, s_i)`(s_i 为该坐标特征尺度,由体系尺寸决定),容差策略落盘为 `tolerance_policies/*.json`,阈值以实测残差分布校准,不拍脑袋定万能数。力定义 `F = -∇U`,符号测试是必测项。

**D5 — 稳定哈希:规范化 JSON + SHA-256。**
规范化规则:键排序;浮点用 Python `repr`(最短往返表示);粒子按 ID 排序、参数按名排序(语义无关的顺序全部规范化);λ、term 按 name 排序。对规范化后的 UTF-8 JSON 串做 SHA-256。哈希只承诺"相同规范化输入 → 相同哈希",不承诺物理正确性(继承计划 §7.1)。

**D6 — CLI:click。**
子命令 `validate / inspect / evaluate / check / reproduce`。入口 `python -m hamiltonianir`(零安装模式下不依赖 console_script)。退出码约定:0 成功、1 验证失败、2 用法错误。

**D7 — 验证规则:注册表 + 统一报告。**
每条规则实现固定协议(`id / applicability / check`),按 system 声明自动判定适用性,不适用的规则输出 `applicable: false` 而非跳过不提。报告 JSON 遵循计划 §5.2 的字段结构(schema_version 0.1 起步,向后兼容规则在 #007 落地)。

**D8 — 测试:pytest + hypothesis,全部固定种子。**
hypothesis 用于性质测试(round-trip、平移不变性、哈希稳定性、F=-∇U),`@settings(derandomize=True)` 或显式 seed,保证重跑一致。golden 数值用 pytest 的 `approx`(显式 rel/abs)断言,期望值来源在测试注释中注明(手算/独立脚本)。

**D9 — M0 物理范围(锁定,扩张需 ADR):**
- 算子:harmonic bond、Lennard-Jones(无 cutoff,全对求和)、有限尺寸直接 Coulomb(无 cutoff、无 PME)、线性 λ 插值 `U(λ) = (1-λ)U_A + λU_B`。
- 边界:vacuum 与正交盒 PBC(最小镜像);不做三斜盒。
- 不做:harmonic angle(延至 M1)、二面角、SHAKE/RATTLE 约束、cutoff/switch、1-4 scaling、PME、混合精度。
- exclusions:支持显式成对排除列表(构造时校验对称、去重);不支持的组合必须报错,禁止静默 fallback。

---

## 3. 仓库骨架(批次 0)

### 3.1 目录树

按计划 §7 建 M0 所需的最小子集(空目录放 `.gitkeep`,M1+ 的目录到时再建):

```text
HamiltonianIR/
├── hamir                                # 零安装 CLI 启动脚本
├── pyproject.toml
├── README.md
├── docs/
│   ├── CONSTRUCTION_PLAN.md            # 本文档
│   ├── RESEARCH_AND_IMPLEMENTATION_PLAN.md
│   ├── semantics.md                    # 批次1 产出:M0 语义范围/单位/错误码
│   └── adr/                            # 决策推翻记录(初始为空)
├── schemas/
│   └── physical-ir-v0.json             # pydantic 导出(生成+入库)
├── src/hamiltonianir/
│   ├── __init__.py
│   ├── hir/            # #003:core.py(Particle/Topology/Selection/Boundary/Lambda)
│   │   └── schema.py   # #001:pydantic 模型层
│   ├── units/          # #002:dimension.py, registry.py, canonical.py
│   ├── operators/      # #004:base.py, harmonic_bond.py, lj.py, coulomb.py, lambda_interp.py
│   ├── derivatives/    # #006:analytic.py, finitediff.py
│   ├── serialization/  # #007:normalize.py, hashing.py, io.py
│   ├── validation/     # #008:base.py, registry.py, rules/, report.py
│   ├── backends/
│   │   └── numpy_ref/  # #005:interpreter.py, kernels.py, report.py
│   └── cli/            # #010:main.py
├── tests/
│   ├── unit/
│   ├── properties/     # hypothesis 性质测试
│   ├── defect_injection/
│   └── corpus/         # #009:体系 fixtures + 期望诊断
├── examples/           # m0_demo.json 等
├── evidence/m0/        # 批次7:Gate 证据(机器可读报告)
├── reproducibility/    # #009:环境指纹 + manifest
├── tolerance_policies/ # #006:容差策略(实测校准后落盘)
└── scripts/            # export_schema.py 等开发脚本
```

### 3.2 零安装运行方式

- `pyproject.toml` 声明包元数据与 pytest 配置(`pythonpath = ["src"]`),**但从不安装**。
- 统一测试命令:`$PY -m pytest`,其中 `$PY = /home/ruigengji/miniforge3/envs/openmm_dev/bin/python`。
- CLI 调用形态(M0 期间):`$PY -m hamiltonianir validate examples/m0_demo.json`。
- 以上约定写进 README 的"从干净环境复现"一节(计划 §12 要求第三方可复现,环境指纹见 #009)。

### 3.3 批次 0 任务定义

| 项 | 内容 |
|---|---|
| 产物 | 上述目录树、pyproject.toml、README 骨架、semantics.md 初稿(目录+标题+待填清单) |
| 验收 | `$PY -m pytest` 可运行且通过(0 个测试也必须正常退出);`$PY -c "import hamiltonianir"`(带 PYTHONPATH=src)成功;计划文档移入 docs/ 后路径在本文档更新 |
| 禁止 | git init(等用户授权);向 openmm_dev 写入任何东西 |

---

## 4. M0 任务卡(按批次)

> 每张卡:目标 / 产物 / 关键接口草案 / 验收标准(测试即验收)。接口是施工参考,实现时可在不改变语义的前提下微调,微调需在施工报告中说明。

### 批次 1

**#001 IR schema v0 及版本策略**

- 目标:HIR 的 pydantic 模型层 + 版本字段 + 导出的 JSON Schema。
- 产物:`src/hamiltonianir/hir/schema.py`、`schemas/physical-ir-v0.json`、`scripts/export_schema.py`、`docs/semantics.md`(M0 范围、规范单位、错误码表)。
- 接口草案:`PhysicalSystemDoc`(顶层,含 `schema_version: Literal["0.1"]`);嵌套 `ParticleTableDoc / TopologyDoc / BoundaryDoc / EnergyTermDoc / LambdaParameterDoc / SemanticsDoc`。所有模型 frozen。
- 验收:
  - 合法 YAML/JSON → 模型 → `model_dump_json` → 再解析,往返逐字段相等(性质测试);
  - 非法输入(坏单位字符串、非法 atom index、悬空参数引用、冲突约定如 vacuum+box)产生**确定性错误**,带稳定错误码(错误码表进 semantics.md);
  - `schemas/physical-ir-v0.json` 与模型导出逐字节一致(防漂移测试)。

**#002 维度和单位系统**

- 目标:编译期量纲检查 + 规范单位转换(D2)。
- 产物:`src/hamiltonianir/units/{dimension.py, registry.py, canonical.py}`。
- 接口草案:`Dimension` 枚举组合;`assert_compatible(pint.Quantity, expected_dimension)`;`to_canonical(value, unit) -> float`。
- 验收:
  - 量纲冲突(给 bond 的 k 传长度量纲)在构造期被拒,错误码稳定;
  - 换算正确性:kcal/mol→kJ/mol、Å→nm、μC→e 与 pint 参考值相对偏差 < 1e-12;
  - 规范单位枚举与 semantics.md 单位表一致(测试读取两边比对)。

### 批次 2

**#003 Particle / Topology / Selection**

- 目标:HIR 核心对象与 ID/索引纪律。
- 产物:`src/hamiltonianir/hir/core.py`。
- 关键纪律(计划 §2.4):区分 **particle ID(稳定标识)** 与 **index(位置下标)**;选择器(atom list / by-type / by-residue / pair)只引用 ID;所有引用在构造期解析。
- 接口草案:`ParticleTable(ids, species, masses, charges)`、`Topology(bonds, residues)`、`Selection` 代数(union/intersection/difference)、`BoundaryCondition`(vacuum | orthorhombic box)、`LambdaParameter(name, states)`。
- 验收:
  - 重复 ID、悬空 bond 引用、空选择、box 非正长度 → 确定性错误;
  - exclusions 列表自动对称化 + 去重 + 自环拒绝;
  - selection 代数性质测试(hypothesis:并/交分配律、空集单位元)。

### 批次 3

**#004 Harmonic / LJ / Coulomb 能量算子(声明层)**

- 目标:算子的声明式定义 + 参数/单位/可微性契约。
- 产物:`operators/{base.py, harmonic_bond.py, lj.py, coulomb.py, lambda_interp.py}`。
- 接口草案:`EnergyOperator` 基类携带 `parameter_contract`(名称、量纲、取值域)、`differentiability`(smooth | piecewise | singular-at-r0 等)、`assumptions`;每个算子给出符号表达式字符串(进 `inspect` 输出)。
- 验收:
  - 参数量纲/取值域违规在构造期拒绝(依赖 #002);
  - 每个算子的手算 golden 值(如 2 粒子 LJ 在 r=σ 处 U=−ε;k=1、r0=1、r=1.5 的 bond 能量)写入单元测试,期望值注明手算来源。

**#005 NumPy reference interpreter**

- 目标:第一个可运行执行路径(D3)。
- 产物:`backends/numpy_ref/{kernels.py, interpreter.py, report.py}`。
- 接口草案:`evaluate(system, positions, box, lambdas) -> EnergyReport`;`EnergyReport.terms: dict[name, TermResult(U, F_contrib, dUdl)]`、`total_energy`、`forces (N,3)`。
- 验收:
  - 能量分解求和与总计一致(固定累加顺序,精确相等);
  - 平移不变性:vacuum 体系整体平移后能量变化 < 1e-10(rel),力差 < 容差(性质测试,规则判定适用性);
  - LJ + Coulomb 二聚体与闭式手算一致;PBC 最小镜像行为有专项测试(构造跨边界的 pair)。

### 批次 4

**#006 Forces 与 dU/dλ(解析 + 有限差分)**

- 目标:D4 的解析梯度与 FD 互检基础设施。
- 产物:`derivatives/{analytic.py, finitediff.py}`、`tolerance_policies/force_fd_v1.json`(初版,实测校准后修订)。
- 验收:
  - 每算子:`F = -∇U` FD 检查,最大尺度化残差 < 策略文件阈值(性质测试覆盖随机小体系,固定种子);
  - λ 线性插值:`dU/dλ = U_B − U_A`,与 λ 方向 FD 互检;
  - 奇点防护:LJ 在 r→0 附近、λ 端点单独用例,行为 = 明确报错或声明适用域,不静默给数。

### 批次 5

**#007 IR normalization 与 content hash**

- 目标:D5 规范化 + 稳定哈希。
- 产物:`serialization/{normalize.py, hashing.py, io.py}`(io 负责读写与模型互转)。
- 验收:
  - 不同构造路径/插入顺序得到的同一语义模型 → 哈希相同(hypothesis);
  - 任何语义改动(单位、参数值、selection)→ 哈希不同;纯格式差异(键序、空白)→ 哈希相同;
  - 报告 schema(evidence)同样纳入版本化与哈希。

**#008 Validation rule API**

- 目标:D7 规则框架 + M0 首批规则。
- 产物:`validation/{base.py, registry.py, report.py, rules/}`;规则:`units_consistency`、`parameter_refs_resolved`、`force_gradient_consistency`、`lambda_gradient_consistency`、`translation_invariance`。
- 验收(= 计划 #008 判据"检出至少 3 类已知错误"):
  - 注入缺陷 A(某算子力符号反转)→ `force_gradient_consistency` fail 且报告定位到该 term;
  - 注入缺陷 B(LJ σ 以 Å 数值直接当 nm 用)→ `units_consistency` fail;
  - 注入缺陷 C(悬空参数引用)→ `parameter_refs_resolved` fail;
  - 每个失败报告含 reproducer 路径 + 适用性声明 + 容差策略 id。

### 批次 6

**#009 Golden corpus 与 reproducibility manifest**

- 产物:`tests/corpus/` ≥3 个体系(双原子 harmonic、LJ 二聚体能量最小点附近、8 粒子 LJ 团簇 + λ 插值);`reproducibility/manifest.json`(python/包版本 via `importlib.metadata`、平台、时间戳)。
- 验收:固定环境重跑,诊断结果与 golden 逐字节一致(报告哈希稳定);能量 golden 数值带独立验算来源。

**#010 CLI:validate / inspect / evaluate / check / reproduce**

- 产物:`cli/main.py`(click)、`examples/m0_demo.json`、README 复现一节。
- 验收:
  - README 单条命令链跑通完整 M0 demo(计划 §12 的五行命令);
  - `check` 对带注入缺陷的 demo 变体输出失败报告 + reproducer 导出;
  - 退出码符合 D6;`--json` 输出机器可读。

### 批次 7 — M0 Gate 证据打包

产物与验收清单见 §5。

---

## 5. M0 Gate 验收清单(批次 7)

`evidence/m0/` 下必须存在且机器可读:

- [ ] **E1 demo 报告**:`m0_demo.json` 的 evaluate 输出(逐项能量、力、dU/dλ)+ IR 哈希。
- [ ] **E2 梯度证据**:全部 corpus 体系的 F=-∇U 与 dU/dλ 检查报告,含实测残差与所用容差策略 id。
- [ ] **E3 缺陷注入证据**:≥3 类缺陷的检出报告(规则 id、定位、seed、reproducer 路径),以及**误报检查**(干净体系全绿)。
- [ ] **E4 复现性**:环境指纹 manifest;重跑命令与结果哈希一致。
- [ ] **E5 测试总况**:`$PY -m pytest` 全绿,测试数、用时、命令原文记录。
- [ ] **E6 语义边界**:semantics.md 的 M0 范围表与实现 capability 一致(不支持项演示报错,而非缺文档)。

对照计划 §12"完成定义"逐条勾稽;任何一条不满足 → 不进入 M1,返回对应批次。

**M0 完成前禁止**(继承计划 §12):自研 PME/FFT、声称生产级 MD、ML/MM 或 ABFE 入核心、用性能截图替代数值验收。

---

## 6. M0 之后(简述,不做详细展开)

| 里程碑 | 首要工作 | 环境增量 |
|---|---|---|
| M1 OpenMM parity | adapter + capability matrix + 同语义 corpus 对照 | 无(openmm 8.5.2 已在) |
| M2 Validation engine | fuzzer(受约束体系生成)、delta debugger、缺陷库扩充 | 无 |
| M3 MIR & passes | 计算 DAG、pass registry、前置条件框架 | 无 |
| M4 JAX backend | 第二可微路径、shape/dtype cache | jax 0.11.1 已在;性能测试到时需 GPU/PBS |
| M5 Kernel 优化 | profiler 证实的瓶颈才写 kernel | GPU 节点 + CUDA/Triton,届时评估 |

---

## 7. 施工规矩(给执行 agent,每批次开工前重读)

继承计划 §11 并叠加用户全局规矩:

1. 一次只做一张任务卡;不扩物理范围(D9),扩张必须先写 ADR。
2. 每个物理算子必须带:假设、单位、reference 测试、力一致性检查、不支持域行为。四件套不齐不算完。
3. 不静默替换 Hamiltonian、边界、静电模型或单位约定;不支持就报错。
4. 不向 `openmm_dev` 写入任何东西;不做任何 git 操作;不碰其他仓库。
5. 每批次结束交施工报告:目标、变更文件、测试命令与结果、已知问题、证据路径、下一张卡。
6. 声称"完成"前必须实际跑过测试并附原始命令与输出;未验证的内容明确标注 unverified。
7. 性能不是 M0 目标;任何"快"的诱惑让位于"对"。

---

## 8. 施工日志

| 批次 | 状态 | 结果摘要 |
|---|---|---|
| 0 骨架 | ✅ 2026-10-26 | 目录树、pyproject(pythonpath=src 零安装)、hamir 启动脚本、计划文档入 docs/ |
| 1 #001+#002 | ✅ | pydantic schema v0.1(17 个错误码全实现)、pint 单位层、schema 导出防漂移 |
| 2 #003 | ✅ | 核心对象:ID/索引纪律、canonical 排序、pair 规范化、selection 解析与代数 |
| 3 #004+#005 | ✅ | 3 算子契约 + NumPy kernel;golden 手算值(含 PBC min-image、λ 混合)全过 |
| 4 #006 | ✅ | FD 梯度互检 + 容差策略实测校准(见 ADR-003) |
| 5 #007+#008 | ✅ | 规范化+SHA-256(置换不变性测试)、5 条验证规则、报告结构、缺陷注入机制 |
| 6 #009+#010 | ✅ | 3 个 corpus 体系(独立 naive oracle 对照)、click CLI 五命令、demo 端到端 |
| 7 Gate 证据 | ✅ | `evidence/m0/` 8 个文件;3/3 缺陷检出、清洁对照零误报;两次生成逐字节一致 |
| M1 OpenMM | ✅ | CustomBondForce 逐对适配器(ADR-002);10 用例 parity 机器精度;capability 拒绝 HI-CAP-003 |
| M2 验证引擎 | ✅ | fuzzer(100 种子全过)、delta debugger(保失败归约)、缺陷库 4/4 检出 + 4 类如实标 future |
| M3 MIR+Passes | ✅ | MIR 三类节点、pass 框架(前置条件/数值门/provenance)、3 个安全 pass;破坏性 pass 被数值门拒绝 |
| M4 JAX | ✅ | 第二可微路径;10 用例 parity ~1e-15、autograd 力一致 ~1e-16、JIT 一致;capability 码 HI-CAP-004 |
| WP6 | ✅ | 逐项 profiler(映射 MIR 节点)+ benchmark 驱动(仅基础设施,无性能声明) |
| 证据 m1–m4 | ✅ | `evidence/{m1,m2,m3,m4}/` + `evidence/summary.json`(哈希锚定) |
| 基础设施补强 | ✅ | MIR 执行引擎、JAX 持久编译缓存(§8.1 key)、autotuner(门+回退+落盘)、多设备接口(HI-CAP-005)、独立 oracle、Reference 平台 parity、三篇文档、CI workflow;证据 `evidence/infra/` |
| 验收修复 A1–A5 | ✅ 2026-11-02 | 修 `docs/ACCEPTANCE_REVIEW_2026-10-26.md` 的 5 个 P1:JIT 改为端点能量混合;`system_fingerprint` v2 覆盖电荷/盒/边界/逐对索引/语义/λ 范围;梯度规则对 NaN/Inf 判 fail、JSON 导出转字符串;pass 数值门比较逐项能量/力/dU/dλ 并覆盖 λ 端点,provenance 标注数值见证 vs 结构论证;autotuner 缓存命中按当前状态重新验门。回归 `tests/unit/test_acceptance_regressions.py`;原探针复跑 `evidence/fix-2026-11-02/`。A6–A9(P2)同日第二轮已修 |
| 验收修复 A6–A9 | ✅ 2026-11-02 | λ 梯度规则在端点用单侧差分(`fd_scalar` 支持定义域);MIR 执行按图结构识别端点,不解析 term 名;三内核和解释器检查能量/dU/dr/散射力/累加结果的有限性,溢出抛 HI-EVL-002(补进 semantics.md 错误码表);平台测试区分注册/float64/parity。新发现:CUDA/OpenCL 只在最后一步转 fp64(Precision=double 仍约 1e-7)→ 后端声明 precision_policy(semantics.md §2a):Reference/CPU=float64(m1_parity_v1),CUDA/OpenCL=mixed(Precision=mixed,新增 m1_parity_mixed_v1,阈值用户 2026-11-02 已确认),其他平台抛 HI-CAP-003。全套 170 passed |
| 插件底盘 P1 准入闭环 | ✅ 2026-11-10 | 声明驱动准入(ADR-004,预印本主张 C 的底盘实现):PluginDoc 声明(frozen pydantic,`src/hamiltonianir/plugins/`)→ 静态检查(选择引用 HI-REF-003、名字占用 HI-REF-006、λ 命名空间 HI-PLG-002、参数契约绑定 HI-PLG-006/HI-UNT-*、"静电只能算一次"审计 HI-PLG-003)→ 黑盒 oracle(逐位确定性、有限性、F=−∇U 5 点 FD、平移不变、PBC 最小镜像不变,失败一律 HI-PLG-004/005,拒绝是报告不是异常);HI-PLG-001..006 进 semantics.md §5;容差 `plugin_oracle_v1` 实测校准(40 几何 seed 20261110,力残差 4.3e-11,余量 >20000×);demo 插件 `examples/plugins/gaussian_pair_bias`(含声明 JSON,文件式 entry_point)+ 静电替换插件过准入;14 类拒绝路径全覆盖。34 个新测试(`tests/unit/test_plugin_admission.py`) |
| 插件底盘 P2 求值接入 | ✅ 2026-11-10 | `evaluate_with_plugins`(plugins/evaluation.py,semantics.md §7a):过审插件作为能量项并入 numpy 参考求值。准入时效门:声明/体系哈希与过审时不符 → HI-PLG-007(过审失效永不求值);displaces 项整体替换,双插件争同项 HI-PLG-006;role_in_hamiltonian 逐项生效(observable 只报告、不入总能量/总力);固定累加序=原生声明序+插件按名序;插件参数求值期重新绑定;插件异常包成 HI-PLG-005。CLI 新增 `admit` 子命令与 `evaluate --plugin`(--param NAME=VALUE:UNIT),拒绝输出带错误码。HI-PLG-006/007 语义扩充进 semantics.md。15 个新测试(`tests/unit/test_plugin_evaluation.py`);**全套 217 passed**;CLI 端到端冒烟已跑:m0_demo 上 admit 12 检查全过、evaluate --plugin 合成总能量正确(160.554 = 原生三项 + 插件 1.456) |
| 收尾 2026-11-10 | ✅ 2026-11-10 | 按 A1–A9 修复后的代码重建 m0–m4、infra 证据与环境指纹(旧证据备份在 `evidence/archive-2026-10-26/`):M1/M2/M4 数值不变,m3 pass provenance 因指纹 v2 变化,pytest 145→219;M0 证据两次生成 manifest 逐字节一致。环境指纹与 10-26 不同(scipy 1.18.1→1.17.1、click 8.5.0→8.4.2,原因未查)。README 状态行更新;commit 草稿重写为四批、无 AI 署名(`.commit_drafts/2026-11-10_1448_four-batches.md`,未提交)。kasuga01 全套 219 passed(CUDA/OpenCL parity 真跑) |
| ADR-005 导入 OpenMM System | ✅ 2026-11-16 | schema 0.2(向后兼容):逐原子 LJ、逐项参数表;四个表算子(公式照抄 OpenMM,含 ½);`importers/openmm_system.py`(范围外一律 HI-CAP-001);NumPy 表内核、MIR TableKernelNode、指纹 v3;OpenMM 后端映射回原生 Force。S4(JAXPBSA,1835 原子)对 OpenMM Reference 逐力:能量 ≤1.03e-13、力 ≤6.6e-15,FD ≤1.6e-9,容差 `import_parity_v1`(1e-10);独立标量 oracle、3 种缺陷注入、5 种拒绝路径均有测试。新发现:OpenMM 8.5.2 库仑常数为 138.93545764438198(本项目 138.935456,相对差 1.2e-8,导入项改为显式声明);OpenMM CPU 原生 NonbondedForce 非 float64(声明 mixed);GPU mixed 在 S4 上键力残差 2.1e-4,超出小体系校准的 m1_parity_mixed_v1,大体系 mixed 容差待定。全套 244 passed(kasuga01) |
| 库仑常数改为 CODATA-2018 | ✅ 2026-11-16 | 用户决定("这个一定要改"):`COULOMB_K_KJNM_PER_MOL_E2` 由 138.935456 改为 138.93545764438198(= OpenMM 8.5.2 实测值);测试中独立写出的常数与金标准值同步更新。m0–m4、infra 证据重建(旧版备份 `evidence/archive-2026-11-10/`):M1 最差能量残差 3.0e-16(原 5.6e-17,仍为机器精度),M2/M4 结论不变,M0 两次生成逐字节一致,环境指纹与 11-10 相同。全套 244 passed |
| 整体设计更新 | ✅ 2026-11-13 | 新增 `PROJECT_DESIGN.md` v0.2：定位、插件目标分类、物理项归属、编译/重编译依赖、四层验证、生命周期、R1–R4 Gate 和未决边界。同步 README/架构/设计导航；不改变执行语义。前序定位审阅实跑插件准入、求值及验收回归 72 passed；本轮文档检查见 `HANDOFF_2026-11-13.md`。MOLINK 仍是探针/mock；无新生产计算。 |

**ADR-003(施工中决策,批次 4)**:FD 检查器由 3 点中心差分升级为 5 点。原因:demo 体系 O–H 键长 ~0.096 nm 且几何位于 r0 附近,sqrt 非线性使 U''' 大、3 点截断误差 ~1e-6 恰好压线——这是检查器的数值问题,不是 kernel 缺陷。5 点后实测最差残差 8.4e-10(阈值 1e-6,余量 >1000 倍),记录于 `tolerance_policies/force_fd_v1.json` 的 `stencil_history`。正式 ADR 见 `docs/adr/ADR-003`。

**已知限制(诚实记录)**:同量纲数量级错误(如 Å 数值当 nm 用)不可被量纲分析检出,需要独立对照等检查;λ 端点锁定 [0,1];LJ/Coulomb 为直接求和(无格子求和);MIR 可执行但复用 NumPy kernel,独立物理 oracle 另设;无积分器/轨迹;GPU 只有 OpenMM CUDA/OpenCL 的 mixed 精度路径(semantics.md §2a);插件底盘 v0.1(ADR-004):无 dU/dλ 契约、无外部状态插件、oracle 进程内执行(无沙箱隔离)、插件求值仅接入 numpy 参考后端(OpenMM/JAX 不评估插件项)、插件参数契约仅限六种规范量纲。完整插件间物理审计、实现/权重/依赖身份与失效、注册/替换/退出治理待扩展;当前 dynamics/reweighting 共用求值总量,真实动力学接入需区分输出;MOLINK 接口与调度分工未定案。

## 9. 快速参考

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
cd /home/ruigengji/HamiltonianIR

# 跑全部测试(零安装,pyproject 里 pythonpath=src)
$PY -m pytest

# M0 demo(批次 6 之后可用)
$PY -m hamiltonianir validate examples/m0_demo.json
$PY -m hamiltonianir evaluate examples/m0_demo.json --backend numpy --observables energy,forces,dudlambda
$PY -m hamiltonianir check examples/m0_demo.json --rules units,force-gradient,lambda-gradient
```
