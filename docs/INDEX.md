# MOLINK 文档索引（2026-12-05 更新）

> **项目状态一页总览：[STATE.md](STATE.md)**（2026-12-05）。
> **最新交接：[12 月 4 日](HANDOFF_2026-12-04.md)**（cuEquivariance 路线 B 正式接入；MACE-OFF24 整模移植、fulda 5090 A4 计时与首次启动加速；下一步是按每步耗时拆解做削减）。当前施工顺序见 [12 月 3 日后续施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)。早期合入和生产构建见 [11 月 30 日交接](HANDOFF_2026-11-30.md)。
> **运行 cuEquivariance 模型必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**（写在运行脚本里；用户 2026-12-04："写脚本但是务必文档提示之后所有人"；证据与适用范围见 [`experiments/2026-12-04_cueq_cache/RESULTS.md`](../experiments/2026-12-04_cueq_cache/RESULTS.md)）。
> **`docs/archive/` 已封存:不读、不当现状**(用户 2026-11-16:"你直接锁上 再也不读  好多历史玩意儿";"完全清理")。
> "代码"列是 2026-11-16 逐项核实的结果(看的是代码,不是文档)。

## 0. 项目结构(三层,用户 2026-11-16)

| 部分 | 管什么 | 代码 |
|---|---|---|
| MOLINK(核心底座) | 模块接入、调度、进程与资源、契约、通用作业 runtime | `molink/`(manifest v0.1+v0.2 分发、ir、legality、scheduler、cache、cli、`observer/`、`forces/`(`openmm_force` 适配器,2026-11-19)、`runtime/`:R1/R2 从 openmm-ES 提取的段循环/worker/消息层/联合 checkpoint,出处见 `molink/runtime/EXTRACTION.md`);`projects/openmm-kokkos/src/`(`MOLINKForce`、`abi.module`、NeighborPairs);`adapters/`、`sdk/` |
| HamiltonianIR | 物理语义、组合是否合理、插件准入 | `physics/hamiltonianir/` |
| KERNELCRAFT | step 内在 GPU 上怎么合 | `compiler/kernelcraft/`（当前 ABI 12，构建见 §4） |

## 1. 描述现有代码的设计稿与契约

| 文件 | 内容 | 代码 |
|---|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`、`MOLINK_CONSTRUCTION_PLAN_v0.1.md` | ARCH 总设计稿与施工计划 | 部分实现(见下各行) |
| `docs/CONTRACT_v0.2.md` | 模块契约 v0.2(用户 10-29"加") | **R4 已做(2026-11-18)**:`molink/manifest.py` 分发 v0.1 force_provider(v0.1 路径逐字保留)+ v0.2 三 kind(kind×policy 组合表;periodic_update 在 manifest.py 内新增校验,observer 惰性委托 `molink/observer/manifest_v02.py`,仍只锁 lagged+sidecar 一格) |
| `docs/MERGE_KOKKOS_PLAN.md` | 与 openmm_kokkos 融合,`MOLINKForce` | `projects/openmm-kokkos/src/MOLINKForce.{h,cpp}` |
| `docs/ABI_MODULE_LOADER_DESIGN.md` | 通用 C ABI 装载器 `abi.module` | `projects/openmm-kokkos/src/`(`KokkosForce.cpp`、`registerCuda.cpp` 等) |
| `docs/NEIGHBOR_LIST_DESIGN.md` | 借 OpenMM 邻居表给 C ABI 模块 | `projects/openmm-kokkos/src/backends/NeighborPairsCuda.h` |
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | JAXPBSA observer + sidecar | `molink/observer/`(58 测试) |
| `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` + `docs/KERNELCRAFT_DESIGN_SUITE.md`(套件索引)→ `KERNELCRAFT_ARCHITECTURE_V0` / `SEMANTICS_V0` / `CONSTRUCTION_PLAN_V0` / `VERIFICATION_BENCHMARKS_V0` / `STEP_SPEC_V0` / `IR_MODEL_V0`;`docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md` | KERNELCRAFT RFC 与 V0 套件 | `compiler/kernelcraft/`:V1 的 `analysis/cost.py`、`lowering/{memory,templates}.py`、`binding_table.py` ABI 10 都在 |
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md`、`semantics.md` | HamiltonianIR 设计与可执行契约 | `physics/hamiltonianir/src/`;plugins 无注册表 |
| `physics/hamiltonianir/docs/adr/ADR-006-observable-record-plugin.md`、`ADR-007-plugin-registry-and-retire.md` | 观测插件类别 `observable_record`;插件登记与退出(逐字段身份,不用 hash);均 2026-11-18 用户接受 | `physics/hamiltonianir/src/hamiltonianir/plugins/{schema,static_checks,oracle,registry}.py`;`molink/observer/admission.py` |

KERNELCRAFT 各批证据:`experiments/2026-11-1{3,4,5}_kernelcraft_*/RESULTS.md`。

## 2. 设计草稿、实现进度与验收

| 文件 | 内容 | 代码 |
|---|---|---|
| `docs/CONTRACT_v0.3_DRAFT.md` | 契约 v0.3 设备层字段 | 无 |
| `docs/CONTRACT_v0.3_ES_DRAFT.md`、`docs/OPENMM_ES_REQUIREMENTS.md` | openmm-ES 走 `periodic_update` 的契约补洞与需求 | 部分实现(2026-11-18 R1/R2/R4:`periodic_update` 校验 + 段循环/联合 checkpoint 运行时在 `molink/runtime/`,`molink run` 可执行;v0.3 草案的 `openmm` 顶层块 / `commit_lag_steps` / `context_owner` 等仍未实现) |
| `docs/RUNTIME_DESIGN.md` | 通用作业 runtime（段循环、联合 checkpoint） | R1/R2/R4 已做。R3 推迟，observer 保留 socketpair。R5 已有生产作业调用共享 runtime，转发层清理与双后端收尾见 [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md)。 |
| `docs/JAX_MLP_DESIGN.md` | JAX MLP `force_provider` | 第 1、2 步已做（2026-11-19）：PJRT 可行性 `experiments/2026-11-19_jax_pjrt_feasibility/RESULTS.md`；`sdk/examples/jax_probe/`（玩具谐和键势，`.pjrt` 加载，真 OpenMM + primary-context shim 闭环验收通过，判据用户 2026-11-19 认可）`experiments/2026-11-19_jax_probe_openmm/RESULTS.md`（181）、`experiments/2026-11-19_jax_probe_fulda/RESULTS.md`（5090）；第 3 步（真实 MLP = DPA4，用户 2026-11-19 定）：导出可行性 `experiments/2026-11-19_dpa4_jax_export/RESULTS.md`；`sdk/examples/jax_dpa4/` 接 `neighbor_pairs`，183 冒烟单点 6/6、NVE 2 ps 正常，306 原子 72 ms/步（DeepmdForce 14 ms/步）`experiments/2026-11-19_dpa4_openmm/RESULTS.md`；fulda：5090 上 TF32 致错已修（导出 matmul 精度 highest），jax_dpa4 14.2 ms/步 vs DeepmdForce 5.0 `experiments/2026-11-19_dpa4_fulda/RESULTS.md`；用户 2026-11-19 改为先直接接 DeepmdForce，同进程共存可行（DeepmdForce 在共存 Context 里的误差变化已查清：OpenMM 带 cutoff 时坐标舍入，非插件问题） `experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md`；MOLINK 接入层 `molink/forces/`（`openmm_force` 适配器 + DPA4 builder + manifest）181 端到端通过 `experiments/2026-11-19_dpa4_molink_adapter/RESULTS.md`；`molink run` 已能执行 force_provider + openmm_force（DPA4 400 步、续跑）`experiments/2026-11-19_dpa4_molink_run/RESULTS.md` |
| `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` | MOL-1 / M-D 第一段:KERNELCRAFT 力区域计划包成 abi.module 接进 MOLINKForce(RFC §11 路径 B);第二段对齐 openmm-ES CV 语义 + CSE | **第一段第 1、2 步已做(2026-11-20,用户"可以")**:`kc_exec_forces`(ABI 11)、`runtime/force_region.py`、`molink_module/libkernelcraft_module.so`;180 / fulda 冒烟:force_region 13 passed;真 OpenMM 对照(DHFR,8 distance + 8 contact,fused / unfused)在 fulda 5090 上 10 行全 PASS(能量判据改为 float 坐标一阶舍入上界,用户 2026-11-20 同意);**第 3 步计时(fulda 5090,DHFR)**:CV 区域每步附加成本,32 个 CV 时 KERNELCRAFT 融合 +18.5 µs / 不融合 +254 µs / OpenMM 原生 +391 µs;2 个 CV 时 OpenMM 原生更便宜(+5.3 对 +10.1 µs,模块固定开销)`experiments/2026-11-20_md_force_region/RESULTS.md`;**第二段代码基础 D1–D6 已做(2026-11-22,用户"可以")**:算子描述符统一入口 + `register_operator`、黑盒算子(FL-5)、CSE 识别与报告(`analysis/cse.py`)、力区域三方成本选择、信息不够自跑 benchmark 并在模块 create 日志里报告、自动标定与按字段比对的缓存;180 冒烟通过,KERNELCRAFT 测试 340 passed,改动前后 78 个基线计划除新增的 `explain.cse` 外逐字节相同。D4 实测验证(180 真 OpenMM DHFR,K = 2 / 8 / 32):三方选择与实测最快全部一致(2 个 CV 选 OpenMM 原生,8 / 32 选融合)。自跑时三个候选在 OpenMM 里实测(`runtime/openmm_bench.py`)也已接上,180 冒烟三个 K 都选对。**第一批算子二面角 + cos / sin(`cv_torsion_bias`,ABI 12)已做(2026-11-23,用户"molink 做"二面角 + cos / sin"示范"")**:180 上 PTP1B C2 的 20 个 CV 与 OpenMM 原生、ost_geom_bias 对拍全 PASS(与 ost 力完全相同),每步附加 KERNELCRAFT 融合 +30.1 µs、ost_geom_bias 0.8.15 +37.4、不融合 +133、OpenMM 原生 +543;fulda 5090 上(用户"跑跑跑")融合 +8.2、ost +19.1、不融合 +102、原生 +439,对拍同样全 PASS `experiments/2026-11-23_md2_torsion/RESULTS.md`。计划 `docs/PLAN_2026-11-22_MD2_FOUNDATION.md`,证据 `experiments/2026-11-22_md2_foundation/RESULTS.md`;具体 CV 算子等 PTP1B 的 CV 清单 |
| `docs/MULTI_MODULE_FORCE_DESIGN.md` | M-B(含 M-C):一个 MOLINKForce 挂多个 abi 模块,共享 gather / scatter / 邻居表;模块侧约定不变 | **已实施(2026-11-20,用户"写")**:`MOLINKForce::addModule`、邻居表去重、K 路 scatter;冒烟通过(力逐位相同、单模块输出不变、openmm-ES 回归一致)`experiments/2026-11-20_mb_impl/RESULTS.md`;构建 `build/mb-20261120T163052` |
| `docs/MOLINK_ASYNC_EXECUTION_DESIGN.md` | MOLINKForce 异步执行：MOLINK 链在侧流上与 OpenMM 的 bonded / nonbonded 并行（`setAsyncExecution`，默认关）；openmm-ES 提的需求，用户 2026-11-24"先解决 openmm-es的问题" | **已实施，冒烟通过（2026-11-24）**：力、轨迹（含读 checkpoint）开 / 关逐位相同；5090 DHFR mixed 每步省 31.4 µs（6%）；`experiments/2026-11-24_molink_async/RESULTS.md` |
| `experiments/2026-11-27_resume_divergence/RESULTS.md` | 直接跑对续跑不逐位相同：纯 OpenMM 就能复现（同样的历史才逐位相同），与 MOLINK、openmm-ES 无关；具体是哪项状态没查清 | 已定位到 OpenMM 内部 |
| [段边界与 B6 实验](../experiments/2026-11-27_boundary_binary/RESULTS.md) | C1–C3 将表和 Sidecar 状态经二进制帧传输并写入 `tables_<step>.npz`，B6 为表分段更新 | C1–C3 已合入运行目录，PBS 33940 已结束。B6 有独立构建。发现 `resume_from` 回退失败缺陷，见 [修复与验收](HANDOFF_2026-11-30.md#优先修复-resume_from)。 |
| [A/B 施工方案](PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md) | A 为 JAX 势与 KERNELCRAFT bias 的同 Context 组合，B 为自有模型的 cuEquivariance 部署 | A0–A4 已取证，A3 单样本判据和 A4 融合净开销仍待验证。B0–B2 全部通过（2026-12-03，含 B2-2 导出器、B2-5 正式路径接入）。B3 已做（2026-12-04）：MACE-OFF24 medium 整模；fulda 5090 A4 计时 cueq 1.914 / 纯 JAX 6.575 / openmm-ml + mace-torch 26.80 ms/步；首次启动 10–17 s。详见下面三个实验行。 |
| [路线 B 详细设计](DESIGN_2026-12-03_CUEQ_ROUTE_B.md) | cuEquivariance `uniform_1d` 经 JAX 导出、在 OpenMM 进程内执行：cue 库装载、跨进程 handle（H1 可复现 / H2 改写后进程内编译）、导出器与模块改动、B0–B3 施工步骤；用户 2026-12-03"直接给 设计稿 详细设计稿" | **B0–B2 完成，B3 已做**。正式路径代码：`molink/jaxmlp/{export,cueq,force}.py`、`sdk/examples/jax_probe/{cueq_loader.h,pjrt_util.h,jaxc.cpp}`、`sdk/modules/jax_mlp/jax_mlp_module.cpp`（未提交）。运行期必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`。 |
| [cueq 探针与正式路径实验](../experiments/2026-12-03_cueq_probe/RESULTS.md) | B1–B2-4 探针（他人补）、验收复核、B2-2/B2-5 正式路径、补测（两模型同进程、库来源、能量噪声） | 全部通过；多卡未测（用户："这个真的测不了"） |
| [MACE-OFF24 JAX 移植](../experiments/2026-12-03_mace_jax/RESULTS.md) | 用 mace 转换器取 cue 原生权重，在 JAX 中重写（`mace_cueq.py`）；FP64 与 mace torch 逐层一致；2080 Ti 两臂对拍与计时 | 通过；适配器仍在实验目录，转正前先问用户 |
| [MACE fulda 三臂计时](../experiments/2026-12-04_mace_fulda/RESULTS.md) | 5090 A4 计时、三臂正确性、nsys、每步时间构成与可砍项 | cueq 1.914 ms/步；下一步可砍项见该文"每步时间构成与可砍项" |
| [cue 首次启动加速](../experiments/2026-12-04_cueq_cache/RESULTS.md) | NVRTC 缓存（不能用）、并行编译（无收益）、`U1D_ALGOS=4`（有效）、fulda 本地盘副本 | 首个 Context 稳定在 10–17 s（原来 79–556 s） |
| `docs/PLAN_2026-11-25_KC_CVPATH.md` | 评估让 KERNELCRAFT 连 cvpath 一起算（P2 里的二面角是 cvpath 的输入，单独拆不出去）；用户 2026-11-25 "keyi" | **Claude 起草，待用户审**；建议先不做（收益上限推算 1–2 %），要做先做第 0 步 |
| `docs/PLAN_2026-11-23_JAX_OPERATORS.md` | 横向扩大：JAX 作为 MLP 底座 = openmm-torch 的替代品（用户 11-24"类似像 openmm-torch"；`JaxForce`、全局参数、8.5.2 / 8.6.1 双版本；统一导出 / 运行期模块、第二个模型、边压实、拆慢在哪、接进 `molink run`）；用户 2026-11-23"B 是的    这个先写一个 计划"、"jax  的 主要是 给 mlp 做底座 的  不用管那面"；方向用户答"可以  你先写计划 。。。"；逐步施工计划 `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` | **任务 1 已做（2026-11-25）**：`molink/jaxmlp/`、`sdk/modules/jax_mlp/`；`experiments/2026-11-25_jaxmlp_base/RESULTS.md`；任务 6（fulda 计时 + nsys）`experiments/2026-11-25_jaxmlp_fulda/RESULTS.md` |
| `docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` | JAXPBSA 准入 → 运行 → 退出施工计划(TODO[H1]) | **H1-0…H1-6 全部完成(2026-11-18)**:HamiltonianIR `plugins/` 的 observable_record(ADR-006)与登记 / 退出(ADR-007),MOLINK `molink/observer/admission.py`;S4 端到端证据 `experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md` |

## 3. 当前的定位、论文、决策

| 文件 | 内容 |
|---|---|
| `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md` | 三层分工(方向 2026-11-17 用户确认;接口细节待定) |
| `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` | 项目定位与论文主线(2026-11-07 写,两层口径;2026-11-17 顶部加 v2 更新块,冲突处以 v2 为准) |
| `docs/PAPER_DRAFT_v4.md` | 当前论文草稿（2026-11-26）。主线为 MOLINK 模块契约与宿主运行时、KERNELCRAFT 宿主内编译和 JAX 力模块。PTP1B 见 §5.9 的 openmm-ES 应用案例。 |
| `docs/PAPER_DRAFT_v3.md` | 论文草稿 v3(2026-11-22:TODO[2b] 宿主内编译实测 + 三方选择、TODO[H1] 准入闭环填掉;runtime/DPA4/M-B 入稿;ZCode;保留作记录) |
| `docs/PAPER_DRAFT_v2.md` | 论文草稿 v2(2026-11-17;保留作记录) |
| [12 月 3 日后续施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md) | 两条续跑故障、KERNELCRAFT CSE 与实际偏置、HamiltonianIR 力模块准入、联合验收。 |
| [12 月 4 日交接](HANDOFF_2026-12-04.md) | 路线 B：验收与修复探针代码，B2-2/B2-5 正式路径，补测；MACE-OFF24 medium 移植到 JAX + cuEquivariance；fulda 三臂 A4 计时（cueq 1.914 / 纯 JAX 6.575 / mace-torch 26.80 ms/步）；5090 首次启动加速与 fulda 本地盘副本；下一步（按每步耗时拆解）与注意事项。2026-12-05 整理。 |
| [11 月 30 日交接](HANDOFF_2026-11-30.md) | 生产验证与构建口径、`resume_from` 失败复现、当时的 A/B 进度与论文整作业对照。 |
| [11 月 27 日交接](HANDOFF_2026-11-27.md) | 合入过程与原始记录，包括 JAX 底座、段边界、B6、OpenMM 续跑分叉、cvpath 评估及组合示例。 |
| `docs/HANDOFF_2026-11-25.md` | 上一份交接(11-23 晚～11-25:MOLINKForce 异步执行(openmm-ES 需求,PTP1B 完整作业 +8.3%);JAX 作为 MLP 底座(openmm-torch 替代)任务 1–5、7 与 shim 加 cuCtxCreate_v4;下一步任务 6 fulda 计时 + nsys;kasuga 窗口) |
| `docs/HANDOFF_2026-11-23.md` | 上一份交接(11-22～11-23:对表、M-B 真实多模块、M-D 第二段代码基础 D1–D6、二面角 + cos / sin 算子(ABI 12)与 PTP1B C2 示范(180 / 5090);下一步把二面角模块接进真实作业,先和 openmm-ES 商量接法;kasuga 窗口 molink-ea) |
| `docs/HANDOFF_2026-11-20.md` | 上一份交接(M-A～M-D:M-B 已实施、M-D 第一段已实施、复杂负载 nsys;接待 openmm-ES;kasuga 窗口) |
| `docs/HANDOFF_2026-11-19.md` | 上一份交接(JAX MLP 第 1–3 步 + DeepmdForce 经 `molink/forces/` 接入,kasuga 窗口);**2026-11-20 用户要求挂起**,挂起说明在文首 |
| `docs/HANDOFF_2026-11-18.md` | 上一份交接(通用 runtime 阶段 1:R1/R2/R4 + 统一入口,ZCode;未封存) |

## 4. 测试入口

molink `openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`(191 passed,2026-11-18 H1-5 后:根 tests 96 + observer 63 + runtime 32;含协议回归、strict==local 逐位、崩溃重放、D4 背压上界、统一入口端到端);HamiltonianIR 在 `physics/hamiltonianir/` 里 `JAX_PLATFORMS=cpu … -m pytest -q -p no:cacheprovider`(282 passed,2026-11-18:原 244 + observable 28 + 登记 10);
KERNELCRAFT `openmm_8.6_dev/bin/python -m pytest compiler/kernelcraft/tests`(本次未跑)。**2026-11-22**:要设 `KERNELCRAFT_LIB_DIR=build/kernelcraft-abi11`(Python 端要求 ABI 11;默认 `build/kernelcraft/` 四个架构都还是 ABI 10);`kernelcraft-abi11` 现有 sm_75 / 86 / 89 / 120 四个架构(2080 Ti 开发卡;3090;4090 / 4080;5080 / 5090,用户 2026-11-22:"因为2080ti是 开发的 我们全是3090 4090 4080ti 5080 5090"),sm_86 / sm_89 当天在 181 只用 CPU 补编;两套都保留、默认目录不换(用户 2026-11-22:"10的一套11 的一套");2026-11-23 起 Python 端要求 **ABI 12**(新增二面角算子),用 `KERNELCRAFT_LIB_DIR=build/kernelcraft-abi12`(四个架构都有,181 只用 CPU 编),模块用 `build/kc_module-abi12`;10、11 两套照旧保留;180 上 340+ 项通过见 `experiments/2026-11-22_md2_foundation/RESULTS.md`。

## 5. 并入的项目

`projects/openmm-kokkos/`(原仓 `/home/ruigengji/openmm_kokkos` 冻结)、`physics/hamiltonianir/`(原仓 `/home/ruigengji/HamiltonianIR` 冻结);说明 `projects/README.md`。

## 6. 待做(用户点名,未开工)

### 6.1 cuPotential 挂接(2026-11-17 立项)

NVIDIA cuPotential:https://github.com/NVIDIA/cuPotential(v0.3.5,early access)。

用户原话(2026-11-17):
- "我们 可以拿这个东西 来测项目和吸收技术"
- "1 和我们互补 2 正好认为 作为插件 可以做实验 他作为插件如何如何  然后（嗯 如何 解决 叫做不同版本兼容关系是加兼容层还是怎么搞 我没想好"
- "然后fulda 是的 我们181 183 是属于上古 不被驱动支持的东西了";"好了  fulda 是 新的驱动"
- "等等。。。 这个可以挂上钩"
- "我们这个项目挂到todo里面  然后之后我要干这个项目"

已核实(2026-11-17,本机命令):fulda RTX 5090 驱动 615.71.09(满足 ≥ R615);181 驱动 580.196.07(580xx 分支,达不到 R615);
`openmm_dev` 带 cudart 12.9,`openmm_8.6_dev` 带 CUDA 13 系 cuFFT(libcufft.so.12)、env 内无 libcudart。

外部资料【未核实:子 agent 读 NVIDIA 文档与 LICENSE 后转述,未逐字核对】:
- 它管 LJ / PME / bonded / 自定义径向势(Lepton 表达式 → NVRTC + nvJitLink 链进邻居遍历);KERNELCRAFT 管 CV 融合、不碰 LJ——两者互补。
- 自带 OpenMM 插件要 OpenMM 8.4 + Python 3.12 + CUDA 13.4;另有纯 C API `libcupo.so`(不透明句柄,调用方给 stream 和全部 device 内存,自建 cell list)。
- 力输出为 device int64 定点(2^32)、x/y/z 分平面、累加不清零;坐标 FP32;能量 FP64。
- 许可证:`libcupo.so` 与头文件为 NVIDIA 专有闭源(LICENSE-cupo.txt),禁止反编译(2.3);**未经 NVIDIA 书面许可不得公开 benchmark / 性能结果(2.12)**;OpenMM 插件源码为 Apache-2.0。

开工时要做的(未排序):挂接方式定稿;能否在 OpenMM 的 CUDA context 里跑;CUDA runtime 版本;替换 `NonbondedForce` 的准入(HamiltonianIR);论文用数前的 NVIDIA 许可。

#### 未确认(Claude 推断)
- 经 `abi.module` 写一层薄模块调 `libcupo`,可不依赖 OpenMM 8.4、不往生产环境装包——即"兼容层就是 abi.module"。未写代码、未验证。
- 它的力格式与 OpenMM CUDA 内部力缓冲区相同(凭记忆);走 `abi.module` 要转 float32,多一次转换、力降到 FP32。
- 物理项被它加速后,CV 开销占比上升,KERNELCRAFT 融合收益应更明显。未测。

### 6.2 openmm-ES 交来的公共执行底层 M-A～M-D

当前实现进度见 §2。M-A 已做发射占比诊断，M-B 已实现并覆盖同 Force 内的 M-C，M-D 已进 OpenMM 宿主，CSE 已能报告共享项，lowering 待做。以下保留 11 月 20 日登记的需求和历史对表。

来源:openmm-ES 窗口(openmm-es-cb)2026-11-20 发来的需求清单;全文在 `/home/ruigengji/openmm-ES/docs/design_cvgraph.md` §0.2、§0.3。
用户原话(用户对 openmm-ES 窗口说的,经该窗口转述;原文记在上述 §0.2,本窗口没有直接收到):"你把他的分工全部丢过去"。
登记时 MOLINK 处于挂起状态(用户 2026-11-20:"你收尾后 立马   把 项目挂起来 我们有 更要急项目"),排期等用户定。
用户原话(2026-11-20,对 MOLINK 窗口):"这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"——M-A～M-D 归 MOLINK 窗口施工。
用户对 openmm-ES 窗口说(经转述):"对面 更急的就是这个啊"——即挂起时说的"更要急项目"就是 M-A～M-D。
**M-D 第二段排先后(2026-11-20)**:openmm-ES 复杂负载 nsys(5090,不用邻居表):q6 820 µs/步(约 69%)、torch 边界读数 361、hydration 144、PATHMSD 56、geomBias 40、coordination 21 `experiments/2026-11-20_md_cv_profile/RESULTS.md`。**M-D 第一段第 1、2 步已做(2026-11-20)**:`docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md`,`experiments/2026-11-20_md_force_region/RESULTS.md`。**openmm-ES R5 已把 R1(transport / state_store / client / process)和 R2(segment / sidecar_runner / worker / multi / multiwalker / trajectory / statistics / interfaces)改为直接用 `molink.runtime` 的模块(2026-11-20,openmm-ES 窗口告知;它们的 SegmentRunner / SidecarRunner 是我们的子类)——改 `molink/runtime/` 这些模块的行为前先通知 openmm-ES**。**M-B 已实施(2026-11-20)**:`docs/MULTI_MODULE_FORCE_DESIGN.md`,冒烟通过 `experiments/2026-11-20_mb_impl/RESULTS.md`(M-C 由它覆盖)。**M-B 真实多模块冒烟通过(2026-11-22,180 2080 Ti)**:KERNELCRAFT 模块 + openmm-ES ost_geom_bias 0.8.10(复杂负载 11 个 CV、2 张邻居表)挂同一个 MOLINKForce,与各挂一个 Force 相比 mixed / double 下能量和力逐位相同,两个模块的 setParameter 都在下一次力评估生效,读 checkpoint 后照旧;single、5090、性能没做 `experiments/2026-11-22_mb_real_multimodule/RESULTS.md`。**M-B 第 0 步已做(2026-11-20,fulda)**:每多挂一个 abi.module Force 每步多约 18 µs,每张重复邻居表多约 16 µs,线性增长 `experiments/2026-11-20_mb_step0_kforce/RESULTS.md`。**M-A 第 0 步已做(2026-11-20)**:现有 nsys 数据(5090,DHFR,4 个用例)里 MOLINK 发射不在关键路径,只捕获 MOLINK 的 kernel 每步最多省约 2 µs(<1.5%);小体系没覆盖。`experiments/2026-11-20_ma_launch_share/RESULTS.md`。

| 项 | 内容 | 触发条件 / openmm-ES 的验收 | MOLINK 现有相关记录 |
|---|---|---|---|
| M-A | abi.module / MOLINKForce 层原生 CUDA Graph capture / replay(= openmm-ES TODOLIST 1120-14);开关显式、默认关 | 每步新坐标与 box;`setParameter` 改的按值 globals 必须生效;`setTableValues` + `updateParametersInContext` 后下一次力评估就用新表(表地址可能变);邻居表重建 / 扩容;续跑后缓冲区重建。验收:openmm-ES `tests/molink` 全套开 / 关逐位相同(含 crash-resume);capture / update / 重捕获 / 稳态 replay 分开计时;性能结论只在 4090 / 5090 | `docs/MERGE_KOKKOS_PLAN.md:242`(捕获后参数被固定);KERNELCRAFT V1-4 graph 执行器(独立执行器,未接 OpenMM)`experiments/2026-11-15_kernelcraft_v1_4_graph/RESULTS.md` |
| M-B | 一个 MOLINKForce 挂多个 abi 模块，共享坐标 gather、力散射、邻居表，模块各自计算 CV | 与分开多个 Force 相比，检查能量、力、确定性归约、改参和续跑 | 已实现并完成真实双模块 mixed / double 对拍。应用侧 composite 单 Force 接入见 [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md)。 |
| M-C | 跨 Force 共用邻居表(d_max 取并集,各消费者自己截断) | M-B 做了就由同一 Force 覆盖;否则才需要。同一 Force 内多 CV 共用表,现有接口已支持,openmm-ES 自己做(S3) | `docs/NEIGHBOR_LIST_DESIGN.md` §2.3;转换开销按表计 `NeighborPairsCuda.cpp:322` |
| M-D | KERNELCRAFT 依赖图、CSE 和融合编译，经 abi.module 接进 MOLINKForce | CSE 输入以 openmm-ES `docs/physics_contract.md` §1 为准，计划报告的请求数、唯一数与依赖用于对拍 | 宿主接入、力区域对拍、三方选择及首批二面角算子均有实测。CSE lowering 和整作业吞吐见 [当前交接](HANDOFF_2026-11-30.md)。 |

**2026-11-22 与 openmm-ES 对表**(用户"可以和对面对表了";对方 openmm-es-08 回复):q6 是 openmm-ES 模块实现问题,已修(0.8.9 CSR、0.8.10 每 warp 2 中心),5090 复杂负载 `--neighbor` q6 745→约 200 µs/步,每步墙钟中位数 1082→535,能量和力与 0.8.8 逐位相同(本窗口读过 openmm-ES `experiments/2026-11-22_q6_csr/RESULTS.md` 核对了这几个数字);openmm-ES `build/molink` 默认模块已是 0.8.10(M-B 当时测的是 0.8.7)。以下是对方告知,本窗口没有核实:torch float64 边界读数(约 361 µs/步)还没处理,归 openmm-ES;1120-09～13 的新原语还没写;真实多模块目前只能凑出 KERNELCRAFT 模块 + ost_geom_bias;M-A 同意不做;M-D 第二段他们倾向等 PTP1B 的 CV 清单(1120-03)定了再做,真要先做就从 coordination / contact 这类开始;runtime 三条建议都不急,顺序是 ② worker 配置注入(含 ③ multiwalker)> ① metric / aux 开关;R2 已在 fulda 验收。04:40 补充(对方告知,未核实):0.8.10 下 openmm-ES tests/molink 185 项全过(fulda),0.8.7 备份在 openmm-ES `experiments/2026-11-22_q6_csr/build_molink_0.8.7_backup/`;用户已同意他们写 torch 边界读数的设计稿,如果要用 MOLINK 模块的 cv 输出,会先来问接口。11-23 补充(openmm-es-62 告知,未核实):openmm-ES 新增 composite 方法(多个 OPES / MetaD 表 bias 放进一个 Sidecar 方法,MOLINK 腿每个分量一个 MOLINKForce)与多 walker OPES;esc.v2 与 molink.runtime 接口未动。PTP1B 基准(0.8.15,openmm-es-9a 告知,未核实;fulda 5090 mixed,48,652 原子,3 轮 × 10,000 步):ms/步 OpenMM 0.209;MOLINK C1 0.226 / C2 0.248 / C3 0.260 / C4 0.272 / C5 0.315;PLUMED(线程扫描取最快)C1 0.404 / C2 0.515 / C3 0.725 / C4 0.768、C5 不支持;C3 + OPES 完整作业 MOLINK 约 0.29、PLUMED 0.714、TorchForce 约 1.53。对 M-D 第二段的含义(本窗口推断):C2 小 CV 只剩约 22 µs,KERNELCRAFT 每步最多省约 10 µs,在 PTP1B 上提速空间小。文件 openmm-ES `experiments/2026-11-22_bench_ptp1b_v2/RESULTS.md`。下午更新(openmm-es-9a 窗口告知,未核实;本窗口只 ls 到备份目录):openmm-ES `build/molink` 已换成 0.8.15(用户同意),geomBiasKernel 由单线程改为每 block 64 线程,PTP1B 8 个配置与 0.8.14 逐位相同,tests/molink 20 个文件全过;5090 上 PTP1B C5 每步 386 → 282 µs;0.8.13 备份在 openmm-ES `experiments/2026-11-22_geombias_split/build_molink_0.8.13_backup/`。午后补充(对方告知,未核实):openmm-ES 的 `ost_geom_bias.cu` 源码已是 0.8.14(新增 trig / cvpath 组合行,不含这两种行的配置与 0.8.13 逐位相同,tests/molink 在 fulda 全过),`build/molink` 仍是 0.8.13;用他们的 build.sh 重编会得到 0.8.14。09:45 更新(对方告知,未核实;本窗口只 ls 看到备份目录存在、`libost_geom_bias.so` 修改时间 08:24,没核对版本号):openmm-ES `build/molink` 已换成 0.8.13(用户"可以 换"),0.8.10 备份在 openmm-ES `experiments/2026-11-22_q6_csr/build_v5`;与 0.8.10 只差 RMSD / PATHMSD / 二级结构的 QCP 旋转(全负载能量相对差约 2e-16、力约 6e-16),其余逐位不变;5090 复杂负载稳态中位数 463 µs/步(q6 约 180、hydration 55、geomBias 16、PATHMSD 20、OpenMM 175)。之后用 PathAMolink / 他们的测试,默认模块是 0.8.13。05:50 补充(对方告知,未核实):openmm-ES 模块正从 0.8.10 改向 0.8.12(用户 J1 / H1 决定:pathKernel 整 warp 并行逐位不变;RMSD / PATHMSD / 二级结构的最优旋转改用 QCP,与 0.8.11 差到舍入级;hydration 恢复 0.8.10 写法),`build/molink` 仍是 0.8.10,等用户说"换"才换、换前通知本窗口;PTP1B 的 CV 清单未定。05:00 补充(对方告知,未核实):torch 边界读数已提速(design_readout O1),一次读数 225 → 18 ms(q6 224 → 17 ms),值只差 float64 求和舍入;openmm-ES `complex_workload.py` 不再默认用 build_v12(0.8.8),之后复杂负载以 0.8.10 为准(11-20 的 nsys 本来就标的是 0.8.8)。

留在 openmm-ES:S1 / S2 / S4 / S6、计划报告、CV 语义与 contract、R5 切换(openmm-ES 仓内调用点改造)。
