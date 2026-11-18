# KERNELCRAFT 施工计划(V0)

> 上游:RFC PART I(V0)、PART VIII;架构 01、语义 02、验证 04、
> step spec [05](KERNELCRAFT_STEP_SPEC_V0.md)、IR/pass [06](KERNELCRAFT_IR_MODEL_V0.md)。
> 本文是 RFC V0 的执行展开,体例沿本仓 `MOLINK_CONSTRUCTION_PLAN_v0.1.md`。
>
> 状态:**施工中**(批次 0–2 完成,2026-11-12/13;批次 3 完成 2026-11-13:CPU
> float64 oracle `<kc>/operators/oracle/`、CUDA kernel `<kc>/backends/cuda/`(sm_75/86/89/120
> 一架构一份),测试 `<kc>/tests/oracle/`、`<kc>/tests/kernels/`,已在 sm_75(2080 Ti)
> 与 sm_120(5090)上运行通过,sm_86/89 只编译,证据 `experiments/2026-11-13_kernelcraft_v0_batch3/RESULTS.md`;
> 批次 4 完成 2026-11-13:执行器 `kc_exec_run`(C++ 多步循环)+ `<kc>/runtime/{executor,trace}.py`
> + `<kc>/tools/trace_print.py`,测试 `<kc>/tests/md/test_nve_short.py`,2080 Ti / 5090 通过,
> 证据 `experiments/2026-11-13_kernelcraft_v0_batch4/RESULTS.md`;
> 批次 5 完成 2026-11-13:`<kc>/verification/{oracle_harness,openmm_oracle,tolerance,nve_drift,
> systems,env_fingerprint}.py`、容差策略 `tolerance/kernelcraft-v0/base.json` 0.1.0、
> `<kc>/tests/verification/`;OpenMM 8.6.1 用 `openmm_8.6_dev`(Reference 轨道;CUDA 轨道
> 协议未通过,原因未查明),证据 `experiments/2026-11-13_kernelcraft_v0_batch5/RESULTS.md`;
> 另:动能观测 `kinetic_energy` 已加进 IR(用户 2026-11-13);
> 批次 6 完成 2026-11-13:`benchmarks/kernelcraft/{run_c0c3,report}.py`,181 2080 Ti 与 fulda 5090
> 各 12 组(C0–C3 × N 1000/4096/10648 × 3 次),证据 `experiments/2026-11-13_kernelcraft_v0_batch6/RESULTS.md`
> (基线数字,不是加速声明);§5 Gate 尚未做正式验收)。

## 1. 锁定决策与开放决策

### 锁定(推翻须 ADR)

| # | 决策 |
|---|---|
| D-1 | **零安装**:构建产物只落 `build/`,不向 `openmm_dev`(生产环境)或任何环境安装/升级任何包;任何环境操作先问用户、拿到当次明确允许才执行(全局规矩三;molink CLAUDE.md 环境表) |
| D-2 | OpenMM 8.6.1 钉版本,仅作 oracle(01 A-2) |
| D-3 | V0 无 CUDA Graphs、无 fusion、无 NVRTC(01 A-3/A-4) |
| D-4 | 每 step 一条显式同步边界;单 stream;执行序全序确定(01 §3) |
| D-5 | 状态身份 = 单调 epoch + `run_id`/`seq`,不用 hash(02 §2) |
| D-6 | 证据纪律:验证报告**不含时间戳**,相同环境+输入给出字节级一致报告;环境指纹脚本单独维护(沿 HamiltonianIR `scripts/env_fingerprint.py` 的成熟做法,移植进本仓) |
| D-7 | 每条 Verifier 规则必须有负向测试证明其会报错(04 §3);没有负向测试的规则视为未实现 |
| D-8 | 未经用户当次允许不做任何 git 操作(全局规矩〇) |

### 已定(2026-11-12;用户"准备施工起来"+ 当次问答确认)

记录:`docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md`。

| # | 决定 |
|---|---|
| O-1 | 代码落点 **`compiler/kernelcraft/`**(用户选) |
| O-2 | **Python 分析层 + CUDA C++ 执行器**(用户选);偏离 RFC §12.1,ADR 已记、RFC §12.1 已加注 |
| O-3 | V0 只用内建算子;spilopelia/JAXPBSA/SEXTANT 接入属**后续版本**(用户:"未来接") |
| SS-1…SS-7 | 05 §7 七条**全部按建议采纳**(用户确认) |

§3 文件清单据此定案:落点 `compiler/kernelcraft/`(下称 `<kc>/`);P0/P1 校验、
IR/分析/Verifier 为 Python;执行器与 kernel 为 CUDA C++。批次 0 已开工
(2026-11-12);批次 3/4/6 仍等 §2 的 GPU 节点与 sm 架构。

## 2. 环境前提(阻塞项)

| 前提 | 状态 | 说明 |
|---|---|---|
| 登录节点 CPU 侧开发/测试 | **可用** | 批次 0–2 与 5 的 oracle 部分不需要 GPU;体例同 molink"无 GPU 可跑全部纯 Python 测试" |
| GPU 节点(CUDA 编译+运行) | **未定** | 批次 3–4、6 需 GPU;与 molink T7(`docs/archive/handoffs/HANDOFF_EXECUTION_PLAN.md` §3-T7(已封存))同一约束,建议共用同一批机器与等待策略 |
| CUDA toolkit / OpenMM 8.6.1 / `openmm_dev` | **已存在,只读** | 不装不卸不升级;OpenMM 从 `openmm_dev` 只读调用作 oracle |
| sm 架构目标 | **已定**(用户 2026-11-13) | 用户原话:"2080ti 3090 3080 4080 4090 5090手边都有 。。。都编。。。"、"75 一直编译到120 （一人一份）"。→ sm_75 / sm_86 / sm_89 / sm_120,**每个架构单独一份 .so**(`build/kernelcraft/sm_<arch>/`);sm_80/90/100 无对应卡,暂不编 |

## 3. 批次拆分(V0;按依赖排序,验收先行)

### 批次 0 · 骨架与 step spec 前端

- 产物:包骨架(落点按 O-1)、`schemas/kernelcraft/step-spec-v0.schema.json`
  (05 §0)、parser、L0 contract 块校验(单位/精度/算子清单)、示例 spec
  (05 §4)。
- 验收:schema 往返一致;缺字段/坏单位/未知算子的负向用例逐一报
  可读诊断(NT-P 表全绿,05 §5.2);**无 GPU 全绿**。

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `schemas/kernelcraft/step-spec-v0.schema.json` | 唯一 schema(仓库顶层 `schemas/`) |
| `<kc>/api/diagnostics.py` | KC-P 码表与统一诊断对象(05 §5) |
| `<kc>/api/operators_registry.py` | 内建算子注册表:效应/单位/accumulation/接线模板(05 §3,SS-2) |
| `<kc>/frontends/step_spec.py` | JSON 加载 + schema 校验(P0 层) |
| `<kc>/frontends/yaml_frontend.py` | YAML→JSON 前端(SS-1) |
| `<kc>/frontends/validate.py` | P1 层语义校验(05 §5.1) |
| `<kc>/examples/step_specs/{c0,c1}.json` | 可运行示例(C2/C3 批次 3 后补) |
| `<kc>/tests/frontend/{test_schema_roundtrip,test_spec_negative}.py` | 往返一致 + NT-P 负向目录 |

### 批次 1 · IR、epoch SSA、效应/别名分析、DAG

- 产物:02 §1–§3 与 06 §1 的数据结构;Elaborate pass(06 §2.0:vv 展开、
  buffer 目录、zero 插入、能量 scratch);epoch 指派 pass;效应/别名 pass;
  依赖 DAG 构建(RAW/WAR/WAW + PHYSICAL 边,06 §2.4 规则表);liveness
  分析(只产 trace 信息,不做复用);DOT/JSON dump 工具(06 §3)。
- 验收:对示例 spec 产出确定性的 DAG 与 epoch 表;同输入字节级同输出
  (D-6,golden 比对,06 §6);别名/未声明 epoch 的负向用例被拒。

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `<kc>/ir/{buffers,nodes,edges,step_ir}.py` | 数据结构(06 §1) |
| `<kc>/analysis/{elaborate,epoch_ssa,effect_alias,dag,liveness}.py` | 五个 pass(06 §2.0–§2.5) |
| `<kc>/tools/dump/{json_ir,dot}.py` | 计划层 dump(确定性纪律 I5/I8) |
| `<kc>/tests/ir/golden/` | 示例 spec 的 IR/DOT/epoch 表字节基线 |
| `<kc>/tests/ir/…` | pass 正向单测 + I1–I8 不变量断言 |

### 批次 2 · Verifier 规则书

- 产物:R-01…R-09(02 §4 与 §4.1 逐条细则)实现 + 诊断码 + 可读诊断输出。
- 验收:04 §3 缺陷注入基线(NT-01…NT-09)**全数落网**(每条注入至少被
  一条规则捕获,且给出正确规则号);合法 spec 零误报。

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `<kc>/analysis/verifier/rules.py` | R-01…R-09 判定算法(02 §4.1;数据源 06 §2.3/§2.4) |
| `<kc>/tests/verifier/test_rules_positive.py` | 合法形态零误报(02 §4.1 各条防误报项) |
| `<kc>/tests/verifier/defect_injection/nt01…nt09` | IR 层注入构造器(06 §6) |
| `<kc>/tests/verifier/test_injection_matrix.py` | NT 矩阵全落网断言 |

### 批次 3 · 内建算子与 oracle kernel

- 产物(CUDA,离线预编译,架构按 §2):force zero、谐键、截断 LJ
  (O(N²) pair)、VV 四分段(含 `F(t)` 复用与 R-06 检查)、
  观测归约(批量拷回);可选 CV(distance、coordination number、
  RMSD 观测,RFC PART I V0)。同期 CPU float64 oracle kernel(numpy)。
- 验收:单算子能量/力对 analytic 解析式在容差策略内(数学形式按 05 §3
  钉死版实现);oracle 与解析式交叉咬合;kernel 负向(越界/别名)测试
  通过。**需 GPU。**

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `<kc>/backends/cuda/kernels/*.cu` | force_zero、harmonic_bond、lj_cutoff、vv 四段;可选 cv_distance、cv_contact、rmsd_observer |
| `<kc>/backends/cuda/binding_table.py` | kernel 绑定表:symbol、launch geometry、arch(06 §1.3 `kernel_binding`) |
| `<kc>/CMakeLists.txt` | 离线预编译(01 A-3);`CUDA_ARCHITECTURES` 按 §2 用户给定(01 A-7) |
| `<kc>/operators/oracle/*.py` | CPU float64 oracle(04 §2.1;与 CUDA 不共享数值代码) |
| `<kc>/verification/cross_check.py` | 三方咬合:解析式 × CPU oracle × GPU kernel |
| `<kc>/tests/kernels/…` | 单算子数值 + 越界/别名负向 |

### 批次 4 · Executor 与 trace

- 产物:拓扑序 launch 发射器(单 stream、同步边界)、执行循环、
  trace 采集与 dump(Graphviz DOT、JSON IR、时间线、buffer 生命期、
  写次数统计,RFC V0"必须实现"清单)。
- 验收:trace 与实际执行逐条对得上(用注入的计数探针核对);连续
  NVE 积分(无 fusion)能量记录正确。**需 GPU。**

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `<kc>/runtime/executor.py` | 全序发射、单 stream、同步边界、跨 step epoch 推进(06 §2.7) |
| `<kc>/runtime/trace.py` | trace events + 写次数探针(06 §3.3) |
| `<kc>/tools/trace_print.py` | timeline / buffer_lifetimes / write_counts 报告 |
| `<kc>/tests/md/test_nve_short.py` | 连续 NVE + 能量记录 + 同步边界断言 |

### 批次 5 · 数值验证 suite(可与批次 3 并行)

- 产物:04 §1 四条证据链的 V0 形态;OpenMM 8.6.1 对齐子集对照
  (04 §2);容差策略文件与标定流程;缺陷注入基线库。
- 验收:04 §2/§3 全部条目通过;报告字节级可复现(D-6,确定性分层见 06 §0)。

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `<kc>/verification/{oracle_harness,openmm_oracle,tolerance}.py` | 双轨 oracle 装载与对照 harness(04 §2) |
| `tolerance/kernelcraft-v0/*.json` | 容差策略文件(04 §2.3;引用版本号,不内嵌裸数字) |
| `<kc>/tests/verification/…` | OpenMM 对齐子集、NVE 漂移统计、注入基线复跑 |

### 批次 6 · V0 最小基准与证据包

- 产物:04 §4 workload(1k–10k 粒子、no-CV/1CV/2CV/2CV+RMSD 四配置)
  的运行脚本与证据包(`experiments/<日期>_kernelcraft_v0_*/`,体例沿
  本仓 experiments,04 §5)。
- 验收:p50/p95 step latency 等指标齐全(04 §5);**明确标注为基线
  数字,不是加速声明**。**需 GPU。**

文件清单(建议形态):

| 文件 | 内容 |
|---|---|
| `benchmarks/kernelcraft/run_c0c3.py` | C0–C3 四配置运行器(体系生成固定种子) |
| `benchmarks/kernelcraft/report.py` | 指标汇总:机器可读 JSON + 人工摘要(04 §5) |
| `experiments/<日期>_kernelcraft_v0_*/` | RESULTS.md 证据包;报告引用容差策略版本号 |

## 4. Work Package 映射(对 RFC §21.1)

| WP(RFC) | 内容 | 覆盖批次 |
|---|---|---|
| A · IR/Verifier | 状态版本解析、Graphviz 生成、非法重排捕获 | 1、2 |
| B · CV codegen | 复用坐标 gather、解析 gradient、distance+contact | 3(可选 CV) |
| C · Scheduling | 粗粒度分区、依赖边、独立开关(图开关 V1) | 1、4 |
| D · Memory | liveness + 打印生命期(arena V1) | 1、4 |
| E · Evidence | 自动 benchmark、数值比较、报告、可复现环境 | 5、6 |

## 5. Gate:V0 退出条件(对齐 RFC V0"验收"原文)

- [ ] 力与能量对高精度参考在预设误差预算内(04 §2 容差策略)。
- [ ] 不使用任何 fusion,正确完成连续 NVE 积分与能量记录。
- [ ] 任何危险图变换都被拒绝,且诊断信息可理解(规则号 + 节点 + epoch)。
- [ ] trace 准确指出同步、数据依赖及大数组写入次数。
- [ ] 缺陷注入基线全数落网(04 §3)。
- [ ] 全部证据字节级可复现(D-6),环境指纹入库。

达标后才谈 V1(CUDA Graph 开关、fusion、memory planner——RFC V1 范围)。

## 6. 风险(V0 子集;全表见 RFC §19)

| 风险 | 应对 |
|---|---|
| 与 OpenMM 对齐子集比不齐(精度/累积模式差异) | 只在严格可对齐子集上比;分栏报告;容差策略显式声明(RFC §16.1 纪律) |
| 范围失控(邻居/约束/PME 提前混入) | 02 §6 边界清单;批次验收即闸门 |
| GPU 节点不可得 | CPU 侧(0–2、5 部分)先行;GPU 侧打包成任务包,体例沿 T7 |
| 环境污染(pip/conda 误操作) | D-1;一切环境操作先问 |
| 双仓文档漂移(MOLINK 契约演进 vs 本套件) | 套件索引 §6 纪律:冲突时本套件优先并回改 RFC;契约字段变更须跑词汇映射对账 |

## 7. V0 明确不做(承 RFC §20 相关条)

不重写 OpenMM forces;不承诺整步单 launch;不把 CUDA Graphs/fusion/JIT
当新发明;不默认 fast-math;不做不公平 ns/day 排名;不接外部插件
(O-3);不碰多 GPU。
