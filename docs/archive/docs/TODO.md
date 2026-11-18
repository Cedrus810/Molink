# MOLINK TODO：把"往里加算法"做成主线（2026-10-27）

> **已封存(2026-11-16,按代码核实后清理;用户"完全清理")。不读、不当现状;见 `docs/archive/README.md`。**

> ~~最新交接：`docs/HANDOFF_2026-11-02.md`~~ **（已过时、已封存；现状见 `docs/INDEX.md`，2026-11-16 标注）**（2026-11-02 15:40；含正在跑的 restraint 运行与全部待决事项）。

> 写者：Claude（kasuga 窗口）。本文分三块：用户原话、已核实的事实（附出处）、Claude 的推断与建议。
> **接手的窗口只把前两块当依据；第 4 节以后全是建议，用户说"加"之前不算定案。**

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` | 设计稿；§0.3 假说、§1.1 MUST（含 same-step 的"不标注"条款）、§4.3 三类模块、§11.5 Gate |
| `MOLINK_CONSTRUCTION_PLAN_v0.1.md` | 现行施工顺序；G0–G5 全是性能门，本文第 4 节建议调整它 |
| `docs/FIXES_2026-10-27.md` | 代码当前状态（F1–F7 已修、CUDA/插件仍缺） |
| `/home/ruigengji/JAXPBSA/docs/ONLINE_SCHEDULING.md` | JAXPBSA 在线接入的真实形态：常驻 worker 进程 + MPS + 迟到结果 |
| `/home/ruigengji/openmm-ES/OpenMM_ES_Plan_v0.3.md` §1、§5、§6、§7.1 | openmm-ES 的真实形态：TorchForce + 段边界提交 + ZeroMQ sidecar |
| `/home/ruigengji/openmm-ES/docs/physics_contract.md` §3、§4 | openmm-ES 的时序契约（版本号、strict / async-lagged） |

## 1. 用户原话 / 用户决定（2026-10-27）

- "问题是 我们一大问题叫做 openmm 带一个torch  加载能慢到爆炸"
- "你看我们还有JAXPBSA  和   openmm-ES  这种算法 等人   我想加进去调度都麻烦 所以整了一套 这个runtime  方便我往里更新算法"
- "这就是 未来目标啊。。。（ 是吧。。。同意吧√  所以这就是项目 有价值的地方啊"
- "是的 总体来说  你完全可以 写道  todo里面 具体怎么搞 为啥这么搞 为啥这个那个接不进来。。。 等等"
- （谈 JAX）"问题是 现在jax 在写着呢 所以 这个runtime 就这么重要 （其实jax 好处就是轻一些 不是一个巨大 库炸nfs"；"是 这样的 他们的jax 接口 不是给jAXPBSA用的 是给MLP用的所以 我俩不是一套runtime了"（路径、形态待用户提供）
- "总而言之 就是 我们的runtime 要把他们沾到一起 别让我开发麻烦死 同意吧"
- "JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的。。。"（即：三者源码都可以为接入而改，不是只包外层）
- （谈 JAX MLP）"这是未来 计划（慢慢来  所以要通用 runtime"（即 JAX MLP 接口还没有现成代码；契约按通用设计，不等它）
- （2026-10-29）"加。。。"（对 `CONTRACT_v0.2` 草案）；"然后 整体 设计的 乱七八糟 项目我都想让你加进去 慢慢来"
- （2026-10-29）"那么 我们 合并项目啊。。。"；选"代码搬进 molink"、"拷贝快照，原项目照常"；"openmm_kokkos 搬过去 剩下的暂时不管。。 那是未来计划 先把他俩 本质 俩性能调控设备融合"。已拷：`projects/openmm-kokkos/`（见 `projects/README.md`）。下一步：MOLINK 与 openmm_kokkos 的融合（执行层：context / stream / buffer / 调度）。2026-10-29 已读完 kokkos 设计稿与施工计划，融合方案 `docs/MERGE_KOKKOS_PLAN.md`；用户 2026-10-29："加在一起MOLINKForce  因为未来 捏到一起"（方案采纳，插件名 `MOLINKForce`）。M0（只改文档）已做：设计稿加 §8.1、方案 §6 两边关卡对照、契约 §4.4 加注。M1 已做（2026-10-29，181）：快照在 molink 内构建通过，`test_kokkos_force_cuda` 83/83，与原项目逐条一致（`experiments/2026-10-29_M1_kokkos_snapshot/RESULTS.md`）。下一步 M2（抽 `MOLINKForce` 公共层），方案 §7 第 3 条已定（用户："我们最后 就只剩下 MOLINK 这个项目了"）：kokkos 从 M2 起只在 molink 开发，原目录冻结。M2 代码已改（2026-10-29）；**2026-11-01 验收通过**：依赖（Kokkos 安装、results、systems）已拷入 molink，Reference 17/17 + plugin_load 3/3、CUDA 83/83，全文输出与改前逐字相同；molink 构建运行不再需要原目录（`experiments/2026-10-30_M2_validation/RESULTS.md`）。**M3 已完成（2026-11-01）**：Tool S C ABI 模块作为 `MOLINKForce("abi.tool_s")` 后端，`test_tool_s_cuda` 41/41，M2 回归无变化（`experiments/2026-11-01_M3_tool_s/RESULTS.md`）。M3 留下的待定：~~周期体系支持~~（2026-11-02 已修：gather 还原 `posCellOffsets` 的平移，`test_tool_s_cuda` 121/121 含 barostat，`experiments/2026-11-02_tool_s_pbc/RESULTS.md`）、~~nsys 零拷贝检查~~（2026-11-02 已做：DHFR mixed 600 步，Tool S 力路径每步 0 次拷贝，差值为常数 H2D +13 / D2H +1 / D2D 0，`experiments/2026-11-02_tool_s_nsys/RESULTS.md`）。**M4 已完成（2026-11-02）**：后端任务声明 → MOLINK IR → `molink plan plugin`（legality + 单 stream 调度）→ `MOLINKForce::setExecutionOrder` 按计划执行；`test_m4_plan_cuda` 37/37（计划与手写顺序逐位一致、非法顺序被拒），M3 回归无变化（`experiments/2026-11-02_M4_plan/RESULTS.md`）。两个后端都没有可重排的余地，M4 没有性能收益。 **Tool S 移到 OpenMM context（2026-11-02，用户："你先把你自己 性能 优化好"）**：DHFR mixed 每步额外开销 +281.30 → +5.50 µs，结果逐位不变（`experiments/2026-11-02_tool_s_openmm_ctx/RESULTS.md`，`MERGE_KOKKOS_PLAN.md` §3.5）；`kokkos.restraint` 仍桥接。 **kokkos.restraint 移到 OpenMM context（2026-11-02，用户选"先修 Kokkos restraint"）**：加 native_cuda 变体（CUDA 默认），Kokkos 变体保留为可移植版本；两个变体结果逐位不变；DHFR mixed 每步额外开销 +256.87 µs → 与 base 分不开（−4.36，在噪声内）；Kokkos 变体仍桥接，+255.80（`experiments/2026-11-02_restraint_openmm_ctx/RESULTS.md`，`MERGE_KOKKOS_PLAN.md` §3.6）。 **openmm-ES 增量适配（用户 2026-11-02："我可以叫他做增量 啊 保持两条腿即兼容性"；"是的  然后你告诉对面大概有什么需求 明确告诉对面增量"）**：已发消息给 openmm-ES 窗口（TorchForce 腿保留为默认与对照，MOLINKForce 作为可选后端逐个 CV 加）。对方已做对拍基准 `openmm-ES/experiments/2026-11-02_molink_parity_baseline/`（DHFR 路径 A φ/ψ umbrella，20 帧，两组全局参数）。MOLINKForce 全局参数已做、冒烟通过：`test_molink_globals_cuda` 83/83，`setParameter` 下一次力评估生效（`experiments/2026-11-02_molink_globals/RESULTS.md`，`MERGE_KOKKOS_PLAN.md` §3.7）。**用户决定（2026-11-02）："cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"**：CV 由 openmm-ES 写成 `abi.h` 模块，molink 不写 CV 后端，只提供底座。molink 一侧要补的：C ABI 后端现在写死 Tool S（`AbiToolSCuda.cpp:188-193` 缓冲区名、每粒子参数含义、后端表条目），要变成按模块 manifest 通用装载。用户（对"要我写通用 C ABI 装载器的设计稿吗？"）："你实验一下"——实验后端 `abi.module` 已做：openmm-ES 的 φ/ψ 模块在 OpenMM context 里端到端跑通，与原生 CustomTorsionForce 同量级误差，中途改参数下一次力评估生效，DHFR mixed 每步开销在噪声内（`experiments/2026-11-02_abi_module/RESULTS.md`，`MERGE_KOKKOS_PLAN.md` §3.9）。未定稿：缓冲区名 / manifest 键 / 不认识的缓冲区怎么处理——定稿设计已写并实施（2026-11-03，用户："那么你先写 你的接口（ 然后再说测量的 事儿"；Python 走 SWIG）：`docs/ABI_MODULE_LOADER_DESIGN.md`；冒烟通过（`experiments/2026-11-03_abi_module_loader/RESULTS.md`）。下一步：openmm-ES 按设计稿 §3 对齐；同卡 TorchForce 对照之后再说。bias 表（路径 B 用，用户："可以"）已做、冒烟通过：`MOLINKForce::addTable` 等，模块经标准缓冲区 `tables` 读，`updateParametersInContext` 后下一次力评估生效（`ABI_MODULE_LOADER_DESIGN.md` §2.9）。 XML 序列化与 Python 包装补全（执行顺序、后端表查询）已做（用户："走起"），冒烟通过；整体性能概览已跑（用户："跑起来"；2080 Ti，DHFR mixed，同卡同一次运行）：φ/ψ umbrella 额外开销 TorchForce +0.464 ms/step、MOLINKForce +0.013 ms/step（约 35 倍），整步 0.750 → 0.299 ms；表更新 1 万个数 MOLINK 约 1 ms、路径 B 100×100 约 4.4 ms（`experiments/2026-11-03_perf_overview/RESULTS.md`）。发现：带 abi.module 的 Context 上 `LocalEnergyMinimizer.minimize` 报错——2026-11-04 已查清并修（用户："1 是的"）：OpenMM 8.5 的 GPU 最小化在能量溢出 float 时另建 CPU Context，`abi.module` 加了 CPU / Reference 平台的宿主中转实现，不再报错（`ABI_MODULE_LOADER_DESIGN.md` §2.10）。`kokkos.restraint`、`abi.tool_s` 在这条兜底路径上仍会报错。 5090（fulda）上全套测试通过、性能概览：φ/ψ 额外开销 TorchForce +0.246 ms/step、MOLINKForce +0.0034 ms/step（约 72 倍），整步 0.388 → 0.145 ms（`experiments/2026-11-04_fulda_5090/RESULTS.md`；用户："好消息 fulda  终于空下来了 快上测试"）。 Kokkos 新装 sm_120（5090 / 5080）与 sm_89（4090 / Ada）两份（用户："可以  编译一个"、"是的顺手编。。。"；`experiments/2026-11-04_kokkos_sm120/RESULTS.md`）；已用它们各编一份 MOLINK 插件（2026-11-04，181，只编未测；插件内 GPU 代码分别全为 sm_120、sm_89，`experiments/2026-11-04_plugin_multiarch/RESULTS.md`）；示例模块 abi_probe / tool_s 加 sm_120 并修了 `CUDA_ARCHITECTURES` 没加引号、以前实际只编 sm_75 的 bug（2026-11-05，用户："可以 120 就是 5090的啊"）；5090 上原生 sm_120 已测（2026-11-05，用户："你看看应该空了可以跑"）：全套测试通过，性能与 sm_75+PTX 现场编译版本分不开（MOLINK φ/ψ +0.0034 vs +0.0034 ms/step，`experiments/2026-11-05_fulda_sm120_native/RESULTS.md`）；sm_89 构建未测。 **openmm-ES 来信（2026-11-05，窗口 `openmm-es-6b`，【对方报告，未核实】）**：MOLINKForce 定为 openmm-ES 的正式第二条力路径（对方转述的用户原话："你可以转起来。。。。明确 MOLINK 做起来 多个方法 都做起来"；设计稿 `openmm-ES/docs/design_molink_leg.md`，M1–M4）；M1 已做：通用模块 `libost_geom_bias.so`，用 `ldr-20261104T163859` 构建，`run.force_backend: molink` 与 TorchForce 对拍在噪声内（`openmm-ES/experiments/2026-11-05_molink_m1/RESULTS.md`）；M2（路径 B）将用表格，插值倾向宿主算样条系数、模块只求值，与设计稿 §2.9 一致，插件这边不用改。对方说现在没有要 molink 做的事。C ABI 模块拿全局参数（用户："这个 你 看你咋办"）：定为运行时每次 enqueue 绑定一个 host 只读缓冲区 `globals`，不改 `abi.h`；等第一个带槽的模块出来再实现（`MERGE_KOKKOS_PLAN.md` §3.8）。下一步按方案是 M5（契约 v0.3 设备层字段，要用户说"加"才改契约）。 2026-11-02 草案已写（用户对"要我把 M5 的契约改动写成草案给你审吗？"答"可以"）：`docs/CONTRACT_v0.3_DRAFT.md`，待用户审，说"加"之前不改契约与代码。 用户 2026-11-02（对"§2.1–§2.4 要并进契约吗？"）："可以但是我们现在可能 优先级 要给 /ruigengji/openmm-ES 这个项目适配"——v0.3 同意，但后排。随后（对"适配具体是哪一种？"）："你先把 它的 需求 搞明白了 然后我们准备 接入打地基"。当前任务：只读梳理 openmm-ES 的需求，写进 `docs/OPENMM_ES_REQUIREMENTS.md`，不改 openmm-ES、不改契约与代码。 已写（含用户指出漏掉的"与整个 OpenMM 的耦合"，§2.2）。用户 2026-11-02 对 F1："搞起来"——F1 草案 `docs/CONTRACT_v0.3_ES_DRAFT.md`：补字段（lag-1 提交、读数精度与 metric/aux、出界行为、背压、`openmm:` 耦合块、多 walker 形态）+ 四种用法的 manifest + 写不出来的缺口 G1–G7；待用户审，§6 有 5 条待决定。 **邻居表（2026-11-10）**：用户解除了 openmm-ES 11-02 对邻居表的挂起（"可以1解除挂起"；"对的 设计然后解除挂起"），方向是借 OpenMM 自己的 nonbonded 邻居表，由 runtime 转成对表发给模块。设计稿 `docs/NEIGHBOR_LIST_DESIGN.md`（用户："可以开工"）。第 0 步读 OpenMM 36a30cb 源码核对完；第 1–3 步已实现，181 冒烟通过：`test_neighbor_pairs_cuda` 84/84（邻居表与全部对暴力枚举逐位相同，含溢出扩容、单独算 MOLINK 组、读 checkpoint、CPU 兜底），回归 0 失败（`experiments/2026-11-10_neighbor_pairs/RESULTS.md`）。第 4、5 步（hydration、Q4/Q6 接入与 5090 计时）是 openmm-ES 的事，已通知（窗口 openmm-es-a4）。速度（2026-11-10，用户"跑起来"；181 2080 Ti，DHFR，abi_probe 对势，A = L 个蛋白重原子 × 全部水氧）：转换每步约 +0.077 ms、与 L 无关；L = 25 时邻居表比全部对慢（0.089 vs 0.037 ms），L = 64 持平，L = 256 快 3.3 倍（0.095 vs 0.317）（`experiments/2026-11-10_neighbor_perf/RESULTS.md`）。第二版转换（warp 投票，用户"优化一波然后5090 跑一下"）：冒烟回归全过；转换 181 0.077 → 0.022 ms、5090 0.015 ms/步；5090 上邻居表约 0.022 ms 不随 L 变，L = 25 时仍比全部对慢（0.010），L = 64 略快（0.025），L = 256 快 3.8 倍（0.084）（同一 RESULTS 末节）。openmm-ES 第 4 步（2026-11-11，窗口 openmm-es-d2，对方报告未核实）：hydration 0.7.0 接 neighbor_pairs，与全部对逐位相同；5090 每步 L = 25 / 64 / 256 全部对 +0.0264 / +0.0423 / +0.1419、邻居表 +0.0317 / +0.0362 / +0.0581 ms，转换约 0.016–0.017 ms（`openmm-ES/experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md`）。对方还报告带邻居表与不带的 Context 上 OpenMM 第 0 组力差 1.75e-4 kJ/mol/nm——**已排除，是 OpenMM 自身**（用户 2026-11-11 "你丢给他 对的"，对照由对方在 181 上跑）：两个都不带表的 Context 之间同样差 1.75e-4；两边设 DeterministicForces=true 后带表 vs 不带表、不带表 vs 不带表都是 0（`openmm-ES/experiments/2026-11-11_molink_neighbor_hydration/diag_dynamics2.log`，本窗口读过日志）。对方已更正自己的推断，并加了"两边都设 DeterministicForces、1000 步轨迹逐位相同"的测试。
  - **明确不做：FP64 物理门 / Tool S 改 FP64**（用户 2026-11-01："问题是 md精度都是fp32为主 你fp64干嘛"；"你写道todo里然后明确不做"）。Tool S 保持 abi 契约里的 float 坐标与力，CPU 变体与 `tests/test_abi_ctypes.py` 不改。模块验收按实际使用精度（single / mixed）对照同精度原生 OpenMM，即 M3 用的判据；施工计划 §4 那条"FP64 <1e-8"的门不再作为本项目的验收项（施工计划原文未改）。下一步按方案是 M4（IR 描述插件内任务）。下面"待跑"一项已完成，保留作记录。
  - **2026-10-30 验证准备已补，插件仍待跑**：新入口 `experiments/2026-10-30_M2_validation/run_m2.sh`，每次使用独立构建/结果目录。节点空闲、当场查负载后先 `host`（两个测试），再 `cuda`（对照 M1 83/83）。**不复跑 M1 脚本，以免覆盖 M1 日志。** 实查冻结 host 目录缺 `test_plugin_load` 和 `libOpenMMKokkosRef.so`，改前 Reference 数值基线使用已存历史日志；插件装载协议单独验，不能宣称已取得改前协议基线。旧 `adapters/openmm_plugin` 骨架停止构建/加载，源文件保留。细节见新入口同目录 README。
- （T0 之后，谈集群）"是的  计算集群上面 全都是冷。。。 然后大量io   所以集群上case 不太一样 （而且有时候是反复启动"

## 2. 已核实的事实（2026-10-27 只读核对）

### 2.1 MOLINK 现在只收"同一步的力"

| 事实 | 出处 |
|---|---|
| 模块种类只有 `force_provider` | `molink/manifest.py:31`（`KNOWN_KINDS`），`:177` 校验 |
| `time_policy` 只允许 `same_step`，其他值硬错误 | `molink/manifest.py:184`–`:189` |
| 设计稿原文允许"标注过的"非同步：MUST 写的是"不能为了异步执行使用未来坐标、上一时刻力或破坏物理采样**而不标注**" | ARCH §1.1 |
| ABI 是进程内 C ABI（create / bind / enqueue），没有进程、sidecar、消息、版本提交的概念 | `sdk/include/molink/abi.h` |
| variant 的 device 只有 `cuda` / `cpu` / `external` | `molink/manifest.py:33` |
| 设计稿的去框架化路线只写了 Torch（AOTInductor）；JAX 只在 §1.1、§3、§7.1 各被提到一次 | ARCH §7；`grep -n jax` |
| OpenMM 插件 `computeForceAndEnergy` 固定返回 0 | `adapters/openmm_plugin/openmm/MOLINKForce.cpp` |
| 缓存键是 sha256（文件内容 + 元数据） | `molink/cache.py:3`、`:31`、`:67` |
| harness 的 `setup_s` 不含 `import torch`（`_nvtx()` 在计时前 import） | `bench/run.py:45`、`:274` |
| A2（openmmml+MACE）`setup_s` = 32.9 s，含 5 步约 0.73 s；M = 1.11 s，A = 1.31 s（各含 20 步约 1.05 s）。CPU Reference、water_1k_v2、各一次 | `runs/acceptance-20261027/{M,A,A2}/result.json` |

### 2.2 JAXPBSA online 的形态（出自其文档，本次未复测）

- 产出是分析量（ΔG_MM/PBSA），**不是力**；每 `interval_steps` 取一帧。
- `AsyncPBSAReporter`：同卡常驻 worker 进程；回调只复制坐标、步数、时间入队；结果**允许迟到，按 `step`/`time_ps` 对齐**；`max_pending` 背压，满了报错或显式 `on_backlog="skip"`。
- worker 环境在 Python 启动前设置：关闭 JAX 预分配（`XLA_PYTHON_CLIENT_PREALLOCATE=false`，否则 JAX 预占 75% 显存、OpenMM Context 起不来）、限 OMP/MKL 线程、MPS 线程限额与优先级。
- JAX 编译与预热全在 worker 里；网格建一次全程不动，每帧只动坐标。
- 用户侧实测（JAXPBSA `RESULTS.md` §18.23，4090）：5000 步间隔 overhead 11.8% → 3.9%（MPS 30%）。
- 出处：`JAXPBSA/docs/ONLINE_SCHEDULING.md`、`JAXPBSA/ONLINE_PLAN.md`。

### 2.3 openmm-ES 的形态（出自其文档，本次未复测）

- 力走 openmm-torch `TorchForce`（路径 A）或 `TorchForce → CustomCVForce → Tabulated Bias`（路径 B）；CV/Bias 必须能过 TorchScript；性能靠 TorchForce 的 CUDA Graphs。
- **参数/网格只在 `integrator.step(n)` 段边界提交**（`setParameter` / `updateParametersInContext`），版本号单调递增，"边界 b 提交的版本管 (b, b+n]"。
- Sidecar 独立进程 + ZeroMQ（协议 `esc.v2`）；`strict`（边界等待）与 `async-lagged`（用最新已到结果，记 `produced_at_step`）两种模式，必须标明；联合 checkpoint、崩溃重放。
- 多 walker 共用一个 sidecar；string / FFS 需要轨迹编排层（多 Context）。
- 自己明确不做：为简单几何 CV 自研 CUDA OpenMM 插件；用 hash 判断身份、缓存或续跑。
- 其 `CLAUDE.md` 记录："在 openmm_dev 里 `import torch` 很慢（以前实测超过 2 分钟）"——旧记录，本次未复测。
- 出处：`openmm-ES/OpenMM_ES_Plan_v0.3.md` §1/§5/§6/§7、`docs/physics_contract.md` §3/§4、`CLAUDE.md`。

### 2.4 环境旁证

- `openmm_dev`（生产环境）的 site-packages 里同时有 `jax-0.10.2` 和 `jax-0.11.1`、`jaxlib-0.10.2` 和 `jaxlib-0.11.1` 两套 dist-info。用户 2026-10-27："这个不冲突 他自己一直报错但是不冲突"。已知情况，不用处理、不用再报告。
- `openmm_dev` 在 NFS（`192.168.1.95:/home/ruigengji`，`df` 显示已用 87%）上。

### 2.5 为什么这两个算法现在接不进来（逐条对照 2.1）

| 需要 | JAXPBSA | openmm-ES | MOLINK 现状 |
|---|---|---|---|
| 非"力"的模块种类 | 分析/观测量 | sidecar 里的状态更新 | 只有 `force_provider`（manifest.py:31） |
| 非 same-step 的时序 | 迟到结果按 step 对齐 | 段边界提交；async-lagged | 只允许 `same_step`（manifest.py:184），比设计稿本身更严 |
| 独立进程 / sidecar | 常驻 worker + MPS | ZeroMQ sidecar | ABI 只有进程内 .so |
| 框架 | JAX（JIT 在 worker、关预分配） | TorchScript 交给 openmm-torch | 只设计了 Torch→AOT；无 JAX、无"包一个现成 OpenMM Force" |
| 运行期参数提交与版本 | 不需要 | 段边界 setParameter / 网格，单调版本号 | 无 API |
| 背压、迟到、失败传播 | `max_pending`、`on_backlog` | strict 等待 / async 继续 / 重放 | 无 |
| checkpoint / 续跑 | 关闭时排空 | 联合 checkpoint、重放 | 无 |
| 缓存身份 | JAX 自带编译缓存 | 明确不用 hash | sha256（cache.py） |
| 力的落地 | 不需要 | 现成 TorchForce / CustomCVForce | 插件返回 0 |

## 3. 当前状态一句话

> **已过时(2026-11-16 标注)**:下面这句写于 10-27;此后 ABI 装载器、邻居表、KERNELCRAFT V0/V1、observer 连接器都已实现。现状见 `docs/INDEX.md`。

MOLINK 已有的代码（IR / legality / scheduler / native CUDA）对准的是"单步内 kernel 级重排"的性能假说；上表里的需求，现有代码一条都还没覆盖。

## 4. 未确认（Claude 推断）：建议的做法与理由

> 以下全是 Claude 的建议。用户说"加"之前，不写进设计稿，不按它改代码。

### 4.1 判断

- 两个算法真正重复造的轮子是**接入胶水**：进程模型、GPU 共享（MPS / 关预分配）、时序（同步 / 段边界 / 迟到）、版本提交、背压、checkpoint、启动预热。MOLINK 的价值应落在把这些胶水做成一份声明式合同 + 一套共用 runtime。
- kernel 级重排、native CUDA lowering 对这两个算法用处不大：openmm-ES 明确不写 CUDA 插件、靠 TorchForce 的 CUDA Graphs；JAXPBSA 的收益来自 MPS 分时，不是 DAG 重排。
- 设计稿的方向不用推翻：§1.1 本来就允许"标注过的"非同步，§4.3 本来就有 Opaque 档，§0.3 本来就把"工程成本"写进了假说。要改的是：契约的覆盖面、施工顺序和验收门。

### 4.2 TODO（按顺序，每条带理由）

- [x] **T0 启动时间分段计时（CPU 冒烟，几分钟）。** 拆 `import torch` / `import jax` / import mace·openmmml / 加载模型 / 建 Context / 前几步。
  **2026-10-27 已跑（181，CPU）：** 冷启动 A2 共 120.5 s，其中 `import mace` 84 s、`import torch` 25 s；同一命令紧接着再跑一遍只要 6.5 s。`import jax` 冷 20 s、热 0.6 s。即 CPU 上慢在冷读文件，不在计算或编译。是否是 NFS 本身造成的未对照；GPU 路径未测。详见 `experiments/2026-10-27_startup_breakdown/RESULTS.md`。
  理由：慢加载是用户点名的痛点，目前没有一组数据能说明慢在哪。若主因是 NFS 上导入，解法是环境放本地或打包，和 MOLINK 无关；若主因是 JIT/编译/预热，常驻预热 worker（T4）才有用。
- [x] **T1 + T2 已定（2026-10-29）：用户审阅草案后说"加"，现为 `docs/CONTRACT_v0.2.md`，并入 ARCH §5.2。** 下面两条是原始要点；契约以 `CONTRACT_v0.2.md` 为准。
- [ ] **T1 契约 v0.2 草案（只写文档）：扩种类与时序。**
  - `kind`：`force_provider`（同一步力）、`periodic_update`（段边界提交参数/网格，对应 openmm-ES 路径 A/B）、`observer`（分析量，可迟到，对应 JAXPBSA）、以后再加 `orchestrator`（多 Context，对应 string/FFS）。
  - `time_policy`：`same_step` / `segment_boundary`（声明段长 n、"b 提交管 (b, b+n]"）/ `lagged`（声明最大迟到、按 step 对齐、必须写进结果）。
  - 理由：这是两个算法接不进来的第一道墙（manifest.py:31、:184），而设计稿 §1.1 已经允许"标注过的"非同步，只是代码没实现。
- [ ] **T2 契约 v0.2 草案：进程与框架。**
  - `process`：`in_process` / `sidecar`（启动命令、环境变量在解释器启动前设置、MPS 限额与优先级、`XLA_PYTHON_CLIENT_PREALLOCATE`）。
  - `framework`：`openmm_force`（包一个现成的 TorchForce / CustomCVForce，Opaque 档）、`jax_worker`、`native_c_abi`。
  - 理由：两个项目的胶水大部分在这里，而且它们已经各自踩过坑（JAX 预分配、MPS 必须在 Context 创建前、env 必须在 Python 启动前）。把这些坑写进合同，下一个算法就不用再踩一遍。
- [ ] **T3 第一个接入对象：JAXPBSA `AsyncPBSAReporter` 作为 `observer` + `sidecar`。**
  - 2026-11-07 设计稿已写（用户："可以"）：`docs/JAXPBSA_OBSERVER_DESIGN.md`，待用户审；没改代码，没改 JAXPBSA。
  - 2026-11-11（用户："是的  准备  这些 然后 准备 jax 哪些玩意儿 我们是不是可以 给他   写设计草稿了"）：通用 runtime 设计草稿 `docs/RUNTIME_DESIGN.md`（建议从 openmm-ES 提取通用部分，§6 四条待定）、JAX MLP 同一步出力设计草稿 `docs/JAX_MLP_DESIGN.md`（建议 JAX 导出 + PJRT 装进 abi.module，先做可行性实验；§6 要用户给 JAX MLP 的位置）。都待用户审，没写代码。**用户决定（2026-11-11）："从 openmm-ES 提取通用部分 才是我们 这个基坐吧。。。"**——runtime 走提取（RUNTIME_DESIGN §3），也回答了契约 v0.2 §8 第 3 条。R0 接口定稿（RUNTIME_DESIGN §7）用户："可以 先 落盘"。下一步 R1（搬传输层、客户端、进程管理、日志存储），开工前先和 openmm-ES 窗口约好；当时列表里没有 openmm-ES 窗口，计划还没发出。
  - JAXPBSA 源码可以改（用户 2026-10-27：三者都是用户开发的，都要动）。目标是把它现有的进程 / MPS / 背压胶水换成 MOLINK 提供的，而不是在外面再包一层。
  - 验收：同一帧的 ΔG 与 JAXPBSA 自己的同步入口一致（沿用它 ONLINE_PLAN §4 的"组合一致"测试）；overhead 不差于它自己的 MPS 30% 结果；记下改完后 JAXPBSA 里还剩多少行接入胶水。
  - 理由：它已经是独立进程 + 报告器，边界最清楚，最容易判断"MOLINK 包一层后是否真的更省事"。
- [ ] **T4 第二个接入对象：openmm-ES 路径 A（umbrella / schedule）作为 `periodic_update`。**
  - 验收：复现 openmm-ES 本地 runner 的 colvar 与版本记录（它的 physics_contract §3 有逐位一致的对照）；记下胶水行数。
  - 再往后才是路径 B、sidecar strict / async-lagged、多 walker。
  - 理由：路径 A 只有段边界 `setParameter`，是"运行期参数提交"最小的切口。
- [ ] **T5 常驻预热 worker（视 T0 结果决定是否做）。** 一次加载 torch/JAX/模型、编译缓存留在 worker 里，多个 run 复用。
  理由（T0 后修订）：T0 显示 CPU 上慢在冷读文件，不在编译。常驻 worker 只能省掉"第二次及以后"的加载；每台机器上第一次的冷读，要靠把环境放到本地盘这类手段解决。环境放本地盘属于改动生产环境，需要用户决定。是否值得做 T5，取决于实际使用中同一台机器上启动多少次。
  集群（用户确认：全是冷启动、大量 IO、有时反复启动）：每次启动都付一遍冷读（181 CPU 实测约 2 分钟，集群节点未测）；反复启动时成本按次数累加，多个作业同时冷读同一 NFS 环境还会互相拖慢。对应两件事：① 作业内只启动一次、常驻进程连续接任务，避免作业内反复启动；② 作业开头把环境作为一个大文件拷到节点本地再展开，把大量小文件 IO 换成一次顺序读（未测，是否更快待对照）。
- [ ] **T6 改验收门（需用户决定）。** 新增"接入门"：每接一个算法记接入后算法里还剩多少行胶水（进程、显存、时序、启动这类代码应移到 MOLINK）、数值与该算法原来的路径一致、overhead 不差于原来的路径。G0–G4 性能门保留但后置，不删除。
  理由：现在的门全是性能门，测不到"方便加算法"这个目标。
- [ ] **T7 缓存身份改成不用 hash（需用户决定）。** 理由：openmm-ES 明确不用 hash，全局规则也不让 Claude 用 hash 判断缓存或续跑。MOLINK 的 `cache.py` 由别的 AI 写成 sha256，只报告，不擅自改。
- [ ] **T8 暂停扩写的部分。** 在 T1–T4 有结果前，不再加 IR / scheduler / native CUDA 的代码。已有代码保留不删。

### 4.3 明确不做（建议）

- 不动 `openmm_dev`（生产环境）。
- 不为接这两个算法去写 native CUDA kernel。
