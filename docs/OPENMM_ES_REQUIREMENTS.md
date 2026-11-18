# openmm-ES 接入 MOLINK：需求梳理（2026-11-02）

> 写者：Claude（kasuga 窗口）。**只读梳理，没有改 openmm-ES、没有改 MOLINK 的契约与代码。**
> 正文（§0–§4）只写用户原话和已核实的事实，每条附出处；Claude 的推断和建议全部在最后一节 `## 未确认（Claude 推断）`，用户说"加"之前不算定案。
> 出处里的路径，`openmm-ES/` 指 `/home/ruigengji/openmm-ES/`。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `openmm-ES/CLAUDE.md` | 该项目的规则、必读清单、环境、硬约束（不用 hash、TorchScript、不自研 CUDA 插件） |
| `openmm-ES/OpenMM_ES_Plan_v0.3.md`（全文） | 唯一设计基准：§1 原则、§4 路径 A / B、§5 Sidecar 与一致性模式、§7 方法谱、§13 不做的事 |
| `openmm-ES/docs/physics_contract.md` | 时序语义：§3 版本与段网格、§4 Sidecar strict / async、§5 D1 hill 时序、§6 多 walker |
| `openmm-ES/docs/protocol.md` | esc.v2：消息、序号、续跑重放、背压、/dev/shm、多 walker |
| `openmm-ES/docs/STATUS.md` | 现在做到哪、性能账本数字、已知问题 |
| `openmm-ES/docs/design_performance_repair_2026-11-01.md` | 该项目自己正在做的性能修复方案（与 MOLINK 的性能目标有交集） |
| `docs/CONTRACT_v0.2.md`、`docs/archive/docs/TODO.md` §2.3 / §2.5 | MOLINK 已为 openmm-ES 写过的契约字段与"为什么接不进来"表；本文逐条对照 |

## 0. 用户原话

- 2026-10-27："你看我们还有JAXPBSA  和   openmm-ES  这种算法 等人   我想加进去调度都麻烦 所以整了一套 这个runtime  方便我往里更新算法"
- 2026-10-27："JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的。。。"
- 2026-10-29："我们最后 就只剩下 MOLINK 这个项目了"
- 2026-11-02："可以但是我们现在可能 优先级 要给 /ruigengji/openmm-ES 这个项目适配"
- 2026-11-02（对"适配具体是哪一种？"）："你先把 它的 需求 搞明白了 然后我们准备 接入打地基"
- 2026-11-02："我可以叫他做增量 啊 保持两条腿即兼容性"（TorchForce 腿保留，MOLINKForce 腿逐个 CV 新增）
- 2026-11-02："cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"（CV 由 openmm-ES 写成 `abi.h` 模块；molink 只做底座）

## 1. openmm-ES 是什么（已核实）

| 事实 | 出处 |
|---|---|
| OpenMM 增强采样框架：CV / Bias 用 Torch 写（必须能过 TorchScript），力接口是 openmm-torch 1.5.1 的 `TorchForce`；另有一个 ZeroMQ Sidecar 进程做 hills、统计、训练、多 walker。动机：高端卡上 MD 已经快，CV / bias（如 PLUMED 在 CPU 上算）成了瓶颈 | `CLAUDE.md`；Plan §0、§1 |
| **路径 A**：一个 `TorchForce` 装全部 CV + 静态 bias（umbrella、walls、随时间调参）；κ、中心是 OpenMM global parameter，段边界 `setParameter` | Plan §4.1；`runtime/openmm_torchforce.py` `PathABias` |
| **路径 B**：每个 CV 一个 `TorchForce`，作为 `CustomCVForce` 的 CV，bias 是 `table()` 网格（1–3 维），段边界 `setFunctionParameters` + `updateParametersInContext`。MetaD / WT-MetaD / OPES 走这条 | Plan §4.2、§7.2；`PathBMetaD` |
| **eABF**：路径 B 加一对虚拟粒子（λ = x₂ − x₁，k=0 键连成同一分子），即**要往 System 里加粒子**，不只是加 Force | contract §5.2；`PathBEABF`；Plan §7.3 冒烟 3 |
| **string**：多 walker（一个 image 一个 walker），每个样本附 d×d metric 张量 | protocol §6 `string`；`docs/design_string.md` |
| 入口：`api.Job.from_config(config, system=…, outdir=…)`；YAML 的 `system / cvs / biases / sidecar / run` 五块；`run:` 键白名单 fail-closed | `runtime/api.py`；`configs/ala2_wtmetad.yaml` |
| 方法谱：①周期更新的 bias（umbrella、MetaD、OPES）②每步统计（ABF 家族，当前做的是子采样 eABF）③轨迹编排（string、FFS） | Plan §7.1 |
| 该项目正在被别的窗口改：2026-11-02 14:27–14:40 `experiments/2026-11-02_perf_sidecar/` 有写入（Sidecar 计时）；工作区有多批未提交改动 | 目录时间戳；`design_performance_repair_2026-11-01.md` §1；`HANDOVER_2026-10-27.md` |

## 2. 它对 runtime 的需求（逐条，已核实）

| # | 需求 | 具体语义 | 出处 |
|---|---|---|---|
| E1 | **段循环 + 段边界提交** | 所有参数改动只在两次 `integrator.step(n)` 之间；边界 b 提交的版本管 (b, b+n]；开 CUDA Graphs 也无一步延迟 | contract §3；Plan §5.3 |
| E2 | **lag-1 提交（D1）** | MetaD / OPES / eABF：边界 b 读 CV → `step(1)` → 在 b+1 提交含 hill b 的表 → `step(n−1)`。最后一个边界的提交跨 run 挂起（`lag_pending`） | contract §5 "When a hill acts"；§5.1、§5.2 |
| E3 | **单调版本号 + 记录** | MD 分配版本号；`bias_versions.jsonl` 记 `{version, step, parameters}`，Sidecar 模式加 `update_id`、`produced_at_step`；colvar 行带当时生效的版本 | contract §3、§4 |
| E4 | **段边界读数（同步点）** | `getState(getPositions=True)` 后用同一 CVSet 图在 float64 重算（不用 mixed 的 `getCollectiveVariableValues`，否则 hill 中心与历史会变）；string 另算 metric，eABF 另读 λ（`aux`） | contract §3 "CV readout"；protocol §6；perf repair §5 R3 |
| E5 | **网格外停止** | 非周期 CV 读数出网格 → `CVOutsideGridError`，在写 colvar / 发样本之前停 | contract §5 非周期表 N1 |
| E6 | **strict / async-lagged 两种模式，必须标明** | strict：更新边界等 RESULT；async：用已收到的最新，记 `produced_at_step`；二者是不同协议 | contract §4；Plan §1-6、§5.3 |
| E7 | **独立 Sidecar 进程 + esc.v2** | ROUTER / DEALER、JSON 单帧、`run_id / walker_id / session / seq / incarnation`、ACK、PING/PONG 判丢包（无超时阈值）、pending 缓冲直到 Sidecar checkpoint 覆盖、断线重放、strict 下重放结果不同即 `SidecarStateConflict`、relaunch 上限 | protocol §1–§5 |
| E8 | **背压（D4）** | 什么都不丢；async 单 walker 最多领先 K 个 checkpoint（默认 1），超出在 checkpoint 处等 | protocol §5；Plan §0.1.1 D4 |
| E9 | **联合 checkpoint + 逐位续跑** | Sidecar 状态随 `CHECKPOINT_DONE` 交给 MD，与 OpenMM checkpoint 一起写 `state.json`；续跑只走 `createCheckpoint / loadCheckpoint`（重复 `setPositions` 会改变 DeterministicForces 轨迹）；strict 下崩溃续跑与不中断运行**逐位一致** | contract §3、§4、§5 "Restart"；protocol §4（D3） |
| E10 | **身份按字段比，不用 hash** | `identity.json` 逐字段比对，改了就拒绝并点名；版本信息进 `run.json`，不算身份 | contract §3 "Run identity"；`CLAUDE.md` 项目约定 |
| E11 | **多 walker 共用一个 Sidecar（D2）** | 启动器起 Sidecar 和 N 个 walker 进程；strict = PLUMED WALKERS_MPI 轮次（barrier）；checkpoint 是一致切面；walker 崩溃整体停、同一命令从共同 checkpoint 续跑；Sidecar 崩溃由启动器 relaunch | contract §6；protocol §7 |
| E12 | **存储纪律** | Sidecar 工作目录在 `/dev/shm`，后台镜像回项目目录；同步路径上只有 MD 自己的 checkpoint 写 NFS（以前 NFS 小文件写 1.4 s 拖慢同步点） | protocol §4 "Storage"、"NFS cost" |
| E13 | **力路径约束** | 模块必须过 TorchScript；不用 `torch.compile`；openmm-torch 会 `torch.jit.freeze`（去掉 `.detach()`）；会主机同步的线性代数会破坏 CUDA Graphs 捕获；跨分子 CV 必须最小镜像（CUDA 按分子平移坐标） | contract §1.2；Plan §14 |
| E14 | **环境** | `openmm_dev` 是生产环境（不装不改）；openmm-torch 1.5.1 只有 `TorchForce`；`PythonTorchForce` 未发版；JAX 是将来（Phase 5）；在 openmm_dev 里 `import torch` 很慢（旧记录 > 2 分钟） | `CLAUDE.md` 环境节 |

### 2.1 已测到的性能事实（与 MOLINK 的性能目标直接相关）

| 事实 | 出处 |
|---|---|
| 5090 / DHFR mixed：平凡 TorchForce 每步 +0.161 ms（插件本身的底价）；路径 A φ/ψ +0.32 → 图精简后 +0.246；路径 B +0.62 → +0.484；原生 CustomCVForce +0.01–0.02 | `STATUS.md` Phase 0 行；`experiments/2026-10-28_perf_ledger/RESULTS.md` |
| nsys（DHFR）：+365 µs/step 里约 140 µs 是 GPU 工作（每步多 182 个小 torch kernel + 13 次整数组 D2D），约 225 µs 是 GPU 空等，在**每步 3 次 `cuCtxSynchronize`** 之后，只在有 TorchForce 时出现 | 同上 |
| 该项目自己的判断：同步来源"尚未由源码/调用栈定位"；"若 trivial floor 仍是主成本，继续打磨小 CV 图的收益有限" | `design_performance_repair_2026-11-01.md` §2 P1、§5 R5 |
| openmm-plumed 对照：181 上 path A 多数 CV 快于 PLUMED；yayoi29（3090 + 5950X，≥8 线程）PLUMED 在所有 CV 上更快；原因没隔离 | `STATUS.md` PLUMED comparison 行 |

### 2.2 与 OpenMM 的耦合（用户 2026-11-02 指出漏了："你少一个东西叫做emm 和 整个openmm 的耦合"）

只读核对 `openmm-ES/src/om_sampling/runtime/{api.py, openmm_torchforce.py}`。openmm-ES 不是"一个挂进 OpenMM 的 Force"，而是**自己拥有整条 OpenMM 链**：建 System、改 System、建 Context、驱动积分、读状态、写 checkpoint。

**(a) 它自己建 Context（`api.Job._wired`，`api.py:302`–`:352`）**

| 环节 | 做法 | 出处 |
|---|---|---|
| System | loader 注册表：amber（`AmberPrmtopFile` / `AmberInpcrdFile`，PME、HBonds 等）、ala2、analytic，或用户 `system_loader: "module:function"` | `api.py:91`–`:166` |
| 积分器 | 固定 `LangevinMiddleIntegrator`（T2），种子 `seed + walker_id` | `api.py:315`–`:318` |
| Platform / 属性 | `getPlatformByName(run.platform)`；属性**只传 `Precision`**（CUDA / OpenCL 时）。`DeterministicForces` 只在测试里设（`tests/ala2_case.py` 等），`api.Job` 不设 | `api.py:321`–`:324` |
| 初始化 | `setPeriodicBoxVectors`；仅 fresh：`setPositions`、`LocalEnergyMinimizer.minimize`、`setVelocitiesToTemperature(seed + 1000000 + k)`；续跑什么都不设，全从 checkpoint 来 | `api.py:325`–`:342` |
| runner | 有表 / 扩展 bias 或配置了 sidecar → `SidecarRunner`，否则 `SegmentRunner`；都拿到这个 Context | `api.py:343`–`:351` |

**(b) 它往 System 里加的东西（必须在建 Context 之前）**

| 组件 | 加什么 | 出处 |
|---|---|---|
| `PathABias` | 一个 `TorchForce`（TorchScript 模块；global parameter 按添加顺序；`setUsesPeriodicBoundaryConditions` = System 是否周期；`useCUDAGraphs`；可选 force group）。没有静态 bias 时不加 Force，只做读数 | `openmm_torchforce.py:84`–`:127` |
| `PathBMetaD` | 一个 `CustomCVForce`，每个 CV 一个 `TorchForce` 作 collective variable，`Continuous{1,2,3}DFunction` 表；非周期轴在表达式里夹取（端点内缩 8 ulp，否则 OpenMM 的 SplineFitter 会让进程 abort） | `openmm_torchforce.py:204`–`:271` |
| `PathBEABF` | **往 System 加 2 个粒子**（质量由 κ、τ 推出）；在 `NonbondedForce` 里给它们补零电荷零 LJ；遇到别的全粒子力（CustomNonbondedForce、GBSA、CustomGB、Amoeba GK、Hippo）拒绝；加 k=0 的 `HarmonicBondForce` 把两粒子连成同一"分子"（决定平移与 barostat 行为）；非周期时加 tether；`CustomCompoundBondForce` 读 λ；再一个 `CustomCVForce` | `openmm_torchforce.py:322`–`:415` |

**(c) 运行期对 Context 的调用**

`step(n)`；`getStepCount`；段边界 `getState(getPositions=True)`（读数，同步点）；`setParameter`（路径 A）；`setFunctionParameters` + `updateParametersInContext`（路径 B / eABF）；`createCheckpoint` / `loadCheckpoint`（续跑唯一通道，不用 `setPositions`）；`getPlatform().getPropertyValue(ctx, "Precision")`（写进身份）。出处：`openmm_torchforce.py:531`、`:567`、`:598`–`:600`、`:715` 等。

**(d) 它依赖的 OpenMM 行为（语义耦合，换 OpenMM 版本或换执行层都要重验）**

| 行为 | 谁依赖它 | 出处 |
|---|---|---|
| 内置积分器在一步**开头**算力 | D1 的 lag-1 时序；`CustomIntegrator` 只给警告 | contract §5 "Integrators"；`openmm_torchforce.py:858` |
| CUDA 按"分子"把坐标平移回盒子，TorchForce 收到的是平移后的坐标；分子由任何 Force 里的 bond 定义 | 跨分子 CV 必须最小镜像；eABF 的 k=0 键；ANTIBETARMSD 要求每条 strand 在一个分子里 | Plan §14；contract §1、§1.3 |
| TorchForce 的 global parameter 按添加顺序、作为 shape (1,) 张量传进 `forward`，dtype 同 positions | 路径 A 的 forward 签名在运行时生成 | Plan §14 |
| `setParameter` / 表的 `updateParametersInContext` 在下一次力评估就生效，开 CUDA Graphs 也无一步延迟 | E1、E2 的版本时序 | G0；contract §3 |
| 表是 OpenMM 的样条（周期三次 / 自然样条），不是 PLUMED 的 | MetaD / OPES 的力；已量化的"声明差异" | contract §5 |
| 重复 `setPositions`（同坐标）会改变 DeterministicForces 轨迹 | 续跑只走 checkpoint | contract §3；Plan §14 |
| OpenMM checkpoint **不含**表的值、版本、`lag_pending` | 这些写在 `state.json`，与 checkpoint 一起才是完整状态 | contract §5 "Restart" |
| 原生 CustomCVForce 在 CUDA double 下的力按 2^-32 定点量化（推断） | 不能当 double 参考，double 对照只用 `plumed driver` | Plan §14；STATUS "Known caveats" |

**(e) 进程与插件层**

- `from openmmtorch import TorchForce`（`openmm_torchforce.py:37`）：MD 进程里要 import torch 和 openmm-torch 插件；每个 walker 是一个独立进程，各自建 Context、各自 import torch。
- TorchForce 每步的固定代价与 3 次 `cuCtxSynchronize` 见 §2.1。
- 同一个 Context 里同时挂 TorchForce 和 MOLINKForce（Kokkos 自建 stream、primary context）：**没有测过**。

## 3. 需求 × MOLINK 现状（逐条对照）

| # | 需求 | MOLINK 契约 v0.2 怎么写（已并入 ARCH §5.2） | MOLINK 代码现状 |
|---|---|---|---|
| E1 | 段循环、边界提交 | `kind: periodic_update` + `timing.policy: segment_boundary`（`segment_steps`、`update_stride`） | 没有：校验器只认 v0.1（`molink/manifest.py:14` `SUPPORTED_ABI = {"0.1"}`，`:31` 只有 `force_provider`）；没有段循环 runtime |
| E2 | lag-1 提交 | **没写**：v0.2 只有"b 提交管 (b, b+n]"，没有"读在 b、提交在 b+1" | 没有 |
| E3 | 版本号与记录 | §3.3 标注规则（policy、mode、`produced_at_step`） | 没有 |
| E4 | 段边界读数 | `inputs.snapshot`（positions / velocities / box / cv_values / group_energies） | 没有；**v0.2 缺 metric（string）与 aux（eABF λ）**，也没写"float64 重算"这类读数精度约定 |
| E5 | 网格外停止 | 没写 | 没有 |
| E6 | strict / async | `timing.mode: strict \| async_lagged` | 没有 |
| E7 | Sidecar + esc.v2 | `process.model: sidecar`；§3.5 写了"从 esc.v2 提炼、由 MOLINK 统一提供"，**是否整体搬进 MOLINK 仍待用户决定**（v0.2 §8 第 3 条） | 没有 |
| E8 | 背压 | 只写了 `lagged` 的 `max_pending` / `on_backlog`（JAXPBSA 的形态）；openmm-ES 的"checkpoint 处阻塞、K 个 checkpoint"没写 | 没有 |
| E9 | 联合 checkpoint、逐位续跑 | `lifecycle: {checkpoint: joint, resume: replay_pending}` | 没有 |
| E10 | 身份不用 hash | §3.8 "续跑身份按字段名逐项比较，不用 hash" | **冲突**：`molink/cache.py` 用 sha256（TODO T7，待用户决定） |
| E11 | 多 walker 共用 Sidecar | **v0.2 明确不做**（`orchestrator` 保留未定义，§6） | 没有 |
| E12 | /dev/shm + 镜像 | 没写 | 没有 |
| E13 | TorchScript / freeze / graphs 约束 | `adapter: openmm_force` + `framework: torch`，`options` 交给适配器 | 没有 Python 侧适配器；插件侧 `MOLINKForce` 只有 restraint 与 Tool S 两个后端 |
| E14 | 环境、慢启动 | `startup: {reuse, stage_env}` | 没有；T0 实测（181 CPU）`import torch` 冷 25 s、A2 冷启动 120.5 s，热 6.5 s |
| §2.2 | 与 OpenMM 的耦合：谁建 Context、改 System（加粒子 / 力 / 定义分子）、依赖的积分器与平台行为、checkpoint 之外的 MD 状态 | v0.2 **没有对应字段**：`adapter: openmm_force` 只说"builder 返回若干 Force"，没写加粒子、改已有 Force、平台属性、积分器要求、谁拥有 Context | MOLINK 现在的 OpenMM 接入只有 `MOLINKForce` 插件（单个 Force），不建 Context、不驱动积分 |

另外三条事实：
- openmm-ES 没有一个独立于自己 runner 的"模块"边界：最接近的是 `PathABias` / `PathBMetaD` / `PathBEABF` 三个构造器（吃 System，往里加东西），Context、积分器、runner 都在 `api.Job` 里。
- v0.2 §4.2 例子里的 builder `om_sampling.runtime.openmm_torchforce:build_path_a` 在 openmm-ES 里不存在；实际入口是 `api.Job.from_config`（`runtime/api.py:195`）。
- openmm-ES 设计稿明确"**不为最简单的几何 CV 自研一套 CUDA OpenMM 插件**"（Plan §13），并且性能修复方案把"插件同步优化、新 CV 原生路由、自研 CUDA/Triton"列为"达到测量门后再单独评审"，不作首批（perf repair §5 R5）。

## 4. 现有张力（事实层面，供用户裁决）

1. openmm-ES 正被另一个窗口修改（今天的 Sidecar 计时工作）；改它的代码要和那边协调，或先只在 MOLINK 一侧动。
2. openmm-ES 的硬约束（不用 hash、不自研简单 CV 的 CUDA 插件）和 MOLINK 现状（`cache.py` 用 sha256；`MOLINKForce` 是自研插件）有冲突点。
3. MOLINK 的契约 v0.2 已经写了 openmm-ES 的大部分形态，但 E2、E4 的 metric / aux、E5、E8 的 checkpoint 背压、E11 多 walker、E12 不在里面；而且 v0.2 的校验器还没实现。

## 未确认（Claude 推断）

> 以下是 Claude 的推断与建议，用户说"加"之前不进正文、不按它改代码或契约。

**推断：openmm-ES 对 MOLINK 的价值可能在两层，性质不同。**

- **(a) 胶水层（E1–E12）**：openmm-ES 已经把段循环、版本、Sidecar 协议、背压、联合 checkpoint、身份检查、多 walker 做完并验证过（strict 逐位续跑）。如果 MOLINK 的 runtime 把这一层"提成通用的"，JAXPBSA 等下一个算法就不用再写一遍——这正是用户说的"别让我开发麻烦死"。风险：openmm-ES 的这层是带大量测试的成熟代码，搬或重写都可能丢掉它的逐位保证。**一个保守做法是 MOLINK 先以 openmm-ES 的实现为"参考实现"，契约字段向它对齐，而不是重写它。**
- **(b) 力路径（E13、§2.1）**：openmm-ES 实测 TorchForce 每步底价 +0.16 ms、每步 3 次 `cuCtxSynchronize`。MOLINK 设计稿 §2 引用的上游旧 `TorchForce` CUDA 路径里有 `cuCtxSynchronize()` 和 `energyTensor.item<double>()`。两者可能是同一来源，**但 openmm-ES 自己记的是"同步来源尚未定位"，没有核实过**。这一层与 openmm-ES 的"不自研简单 CV 插件"约束直接冲突，要用户先定。

**建议的"打地基"顺序（只是建议）：**

1. **F1 契约补洞（只写文档）**：把 E2（lag-1 提交）、E4 的 metric / aux 与读数精度、E5（网格外停止）、E8（checkpoint 背压 K）写进契约（v0.2 的补充或并入 v0.3），再用这套字段把 openmm-ES 的四种用法（路径 A umbrella、路径 B MetaD、eABF、string）各写一份 manifest，看哪些写不出来——写不出来的就是缺口。不动任何代码。
2. **F2 实现 v0.2 校验器**（`CONTRACT_v0.2.md` §7 的那张表，至今未做），能校验 F1 的四份 manifest。
3. **F3 用户决定**：esc.v2 是否由 MOLINK 统一提供（v0.2 §8 第 3 条）；多 walker（E11）是否进契约；`cache.py` 的 sha256（T7）。
4. **F4 之后才碰代码**：MOLINK 侧段循环 runtime 以 openmm-ES 的 `SegmentRunner` / `SidecarRunner` 为参考，用 openmm-ES 现有的 strict 逐位续跑测试作为验收；openmm-ES 原目录不改，除非用户另行安排、并和正在改它的窗口协调。

**没查的事**：openmm-ES 测试矩阵全量能否在 MOLINK 一侧原样复用；`api.Job` 的配置能否机械地转成 MOLINK manifest；多 walker 下 MPS 的部署形态。
