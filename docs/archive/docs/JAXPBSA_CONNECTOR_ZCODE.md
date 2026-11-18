# JAXPBSA 连接器思路(ZCode,2026-11-15)

> **已封存(2026-11-16,用户"你清理清理 我叫你清理文档")。不读、不当现状;见 `docs/archive/README.md`。**

> **状态:ZCode 起草,待用户审。** 只写了本文档,没改任何代码,没动 JAXPBSA。
> 与既有两份稿的关系:Claude 的 `docs/JAXPBSA_OBSERVER_DESIGN.md`(11-07,待审)定了 observer + sidecar 这一档的形态,**本稿不推翻它**,分工表、入口形状、验收判据都沿用;`docs/RUNTIME_DESIGN.md`(11-11,R0 用户已"可以 先 落盘")定了 runtime 从 openmm-ES 提取。本稿回答的是两份稿之间当时悬着的事:**连接器挂在哪个通道上、按什么顺序做才不被 openmm-ES 的节奏卡住**,外加我逐行核对两边代码后要修正的几处细节。

## 必读(开工前)

| 文件 | 为什么读 |
|---|---|
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | 主体设计(三样分开、入口、传什么、标注计时、验收);本稿只在标注处改它 |
| `docs/RUNTIME_DESIGN.md` §3、§6、§7.5 | 通道二选一的来龙去脉;R0–R5 顺序;observer 在其中的位置(R3) |
| `docs/CONTRACT_v0.2.md` §3.2–§3.7、§4.1、§5 | 本连接器实现的就是 §4.1 那一行组合 |
| `/home/ruigengji/JAXPBSA/jaxpbsa/online_async.py`、`_online_worker.py` | 被认领的胶水本体(本窗口 11-15 全文重读) |
| `/home/ruigengji/JAXPBSA/ONLINE_PLAN.md` §0、`docs/ONLINE_SCHEDULING.md` | 三条契约(网格不动、只动坐标、越界不静默)与调度行为 |
| `/home/ruigengji/JAXPBSA/CLAUDE.md` | main 冻结 3737870、论文收尾、GPU 规矩(4090/5090 只跑有决策后果的实验) |

## 0. 本窗口自己核对过的事实(2026-11-15)

| 事实 | 出处 |
|---|---|
| `online_async.py`(364 行)、`_online_worker.py`(61 行)行为与 11-07 稿 §1 所列一致;PBSA 专属的只有 `_OnlineFactory`、`from_system`、首帧溶质尺寸检查三处 | 本窗口逐行读过 |
| `molink/manifest.py` 仍只认 v0.1 / `force_provider` / 非 `same_step` 报错(`:14`、`:31`、`:184`) | 本窗口 grep 核对 |
| `molink/runtime/` Python 包**还不存在**(`molink/` 下只有 cache/cli/ir/legality/manifest/scheduler);仓库根 `runtime/` 是另一回事(原生微运行时,Phase 3 未实现) | `ls` 核对;R1 未开工 |
| JAXPBSA 侧没有任何 molink 入口文件(`molink_entry.py`、`molink_manifest.yaml` 都不存在) | grep 全仓核对 |
| JAXPBSA main 冻结在 3737870(2026-09-30),论文收尾中;现有 online 入口不动 | JAXPBSA `CLAUDE.md` |
| R1(搬 esc.v2 传输层)还没开始,开工前要先和 openmm-ES 窗口约,且对方仓库几乎每天在变 | `archive/handoffs/HANDOFF_2026-11-10.md` 补记(已封存)、RUNTIME_DESIGN §5 |

## 1. 一句话定位

JAXPBSA 自己已经把最难的那半做完了:常驻 worker、启动前环境、MPS 检查、有界队列、迟到对齐、共享时钟、可重试关闭、遗弃兜底,全在 `online_async.py` 里且有 15 个测试。**连接器不是帮 JAXPBSA 补功能,而是把这约 420 行胶水从算法仓库认领进 MOLINK runtime,换回一个约 30 行的入口函数加一份 manifest。** 所以成功标准是 A4(胶水行数)和 A2(数值逐列一致),不是性能——这与 11-07 稿 §4 一致,本稿照认。

## 2. 核心决策:连接器挂在哪个通道上

RUNTIME_DESIGN §6 第 3 条把这个悬着(倾向统一 esc.v2 通道,R3 前请用户确认)。本窗口把两条路摆开:

| | A:等 R1,直接上 esc.v2 | B:socketpair 先行,传输留缝,R3 换 |
|---|---|---|
| 外部依赖 | 三处:R1 要先和 openmm-ES 约好;esc.v2 加 FRAME/RECORD 消息类型要改 `protocol.md` 并与对方约版本号;对方仓库每天在变 | 零:两边代码都冻结可用 |
| 见到 A2/A4 证据的时间 | 被 R1 卡住,不可控 | 步 1–3 走完就有 |
| 返工 | 无 | 传输胶水约百行量级(未写码,估)要换一遍 |
| 与"基座"决定的关系 | 完全一致 | 最终状态一致,过程多一版 |

**本窗口推荐 B,附一个硬约束:socketpair 版的信封字段与 esc.v2 核心同构**(`run_id`/`seq`/`step` + 原始 float64 附加帧),且传输收在一个小接口后面(父进程 pump 与 worker 收发各一对函数)。这样 R3 是换缝、删百行,不是重设计。两样东西天然不受换通道影响,是这条路的根据:

- JAXPBSA 侧两个新文件(`molink_entry.py`、manifest)与传输零耦合,一次写好,R3 不用动;
- reporter 语义(队列、背压、计时、关闭)与 14 个行为测试全部传输无关。

同时注意:observer 用不上 esc.v2 的大头(ACK、PREPARED→COMMITTED、重放、联合 checkpoint——契约 §4.1 是 `checkpoint: none, resume: fresh`)。observer 真正与提取 runtime 共用的是**进程启动与环境、worker 骨架、日志存储、时钟约定、背压策略**,不是那根线。所以 B 的切法是:共用 RUNTIME_DESIGN §7.2 里 R1 的四件(`process.py`、`state_store.py` 等)里与传输无关的部分,线自己走。

> 这条与 11-07 稿(自定 socketpair 协议)和 RUNTIME_DESIGN 的倾向(统一通道)都不同,是本稿唯一的路线级建议,**由用户定**。

## 3. 认领清单:哪些行为必须原样搬(逐条在代码里核过)

11-07 稿 §2.3 的组件表照用。这里补它没点名、但我读码后认为**照搬时不能"顺手修正"**的五个细节:

1. **PYTHONPATH 保序**(`online_async.py:88`–`93`):worker 继承父进程 `sys.path` 并去重,防 `scripts/` 遮蔽库或标准库——JAXPBSA 踩过的实坑。MOLINK 的进程启动件要保留此行为。
2. **队列容量是 `max_pending + 1`**(`:172`、`:336`):多出的槽留给 shutdown 哨兵,且准入按"含正在算的帧"计。别改成裸 `max_pending`。
3. **初始化失败不杀子进程**(`:199`–`207`):关 IPC 让 worker 自然退出,最多等 5 秒——强杀 CUDA/MPS 客户端可能连累同卡 OpenMM。close(timeout) 可重试同理由。
4. **首帧尺寸检查的接口**(`:317`):runtime 不懂"参考尺寸",由模块在 `build` 返回的元数据里给(11-07 稿 §2.4 末条留了口,本稿落成:元数据带 `ref_extent`,runtime 首帧比值 1/3–3 之外报错)。
5. **报告对齐间隔网格**(`:293`):`interval_steps - currentStep % interval_steps`,续跑后帧号仍落在 interval 的整数倍上。

## 4. 两处与 11-07 稿不同的取舍(请用户裁决)

1. **CSV 由父进程写,worker 只回传 record。** 11-07 稿 §2.3 写"worker 把结果写进结果文件并回传"。建议反过来:落盘、列序、meta.json 标注本来就是 runtime 职责(契约 §3.3),而且这样 JAXPBSA worker 除入口契约外不 import 任何 MOLINK 代码;提取形态里也是 sidecar 不写文件、runner 写日志(RUNTIME_DESIGN §1.2)。要保留的行为只有"每条立刻 flush"。
2. **manifest 里 `dtype: float64`。** 契约 §4.1 的例子写的是 `float32`,但实际通路是 float64(`online_async.py:313`;JAX 数组精度另由 worker 里 `set_precision` 设,与线上 dtype 是两回事)。JAXPBSA 的 manifest 按 float64 写;契约例子留到下次改契约时顺手更正。

## 5. JAXPBSA 侧:两个新文件,不动任何现有文件

- `jaxpbsa/molink_entry.py`:`build(config) -> analyze(coords_A) -> dict`(11-07 稿 §2.4 的形状),外加一个小辅助:把 System→XML、Topology→PDB、`solute_idx`/`ligand_local_idx`/`ref_coords_A`→`.npy` 写进作业目录(契约不传 pickle)。
- `jaxpbsa/molink_manifest.yaml`:11-07 稿 §2.2 的分法(manifest 只放 policy 与默认值,`interval_steps`/`max_pending`/`on_backlog`/`atoms` 归实例配置)。

- 冻结兼容:main 冻结 3737870 + 论文收尾;两个新文件不改现有文件、不加依赖,与冻结不冲突(11-07 稿 §3 已这么设计,本稿确认可行)。
- 拓扑走 PDB 回读有一个已知风险:`assign_radii` 在回读 Topology 与原对象上是否同半径——JAXPBSA 自己的 ONLINE_PLAN S1 就列了这条一次性检查,必须进步 3 验收。
- 谁写:**建议 MOLINK 侧窗口写**(入口形状由 MOLINK 契约决定)、JAXPBSA 窗口审并跑数值对照;反过来亦可,待用户定。

## 6. 步骤与验收(把通道依赖标出来)

| 步 | 做什么 | 验收 | 依赖 | 机器 |
|---|---|---|---|---|
| 1 | 校验器认 v0.2 的 observer+lagged+sidecar+python_callable 这一种组合(其余 v0.2 组合仍报未支持) | 契约 §4.1 manifest 过;改 policy/kind 报错;v0.1 单测照旧 | 无 | 无 GPU |
| 2 | MOLINK 侧 observer 通道:reporter 语义(§3 五条细节)、进程/环境、背压、计时、关闭、传输缝、父进程落盘;§3 认领清单逐条 | 用 CPU 假分析函数照搬 11-07 稿列的 14 个行为测试(Reference 平台) | 无(不依赖 R1) | 181 |
| 3 | JAXPBSA 入口 + 数值对照(A2) | `build` 的分析函数与 `OnlineMMPBSA.__call__` 同帧逐字段同;同组已存帧,MOLINK 通路 vs 同步 `PBSAReporter` 逐列同(沿用 `test_real_analyzer_in_child_matches_synchronous_result` 的比法);PDB 回读半径检查 | 步 2 | 181 冒烟 |
| A3 | 开销对照:MOLINK 通路 vs `AsyncPBSAReporter` 交替跑,报 ns/day、`max_latency_s`、`drain_s` 与重复间范围;不设通过线 | 先报计划表等"跑" | 步 3 | 大卡(4090/5090 须说明决策后果,见 JAXPBSA CLAUDE.md) |
| A4 | 接入工作量:JAXPBSA 侧新增行数 vs 被认领的 `online_async.py`+`_online_worker.py` 行数 | 记录进定位稿 §3.2 | 步 3 | 无 |
| R3 | 传输缝换 esc.v2(FRAME/RECORD 消息类型与 openmm-ES 约版本号) | 步 2 行为测试 + A2 重跑;socketpair 版删或留作备用腿,届时用户定 | R1 | 181 冒烟 |

## 7. 风险

- **只有一个使用者**(ARCH §13):observer runtime 现在只有 JAXPBSA 一个用户;依据是开发成本,不是性能。第二个使用者出现前不为其加接口。与 11-07 稿 §5 同条,照认。
- **通道返工**(若选 B):传输胶水约百行量级(估,未写码);信封同构约束把返工压在缝上。
- **R1 节奏不受本连接器控制**:esc.v2 换版本要 openmm-ES 配合;B 方案只是让 A2/A4 不等它,最终统一仍看 R1。
- **环境**:全程不装不卸;`openmm_dev`/`openmm_8.6_dev` 生产环境只读使用。181 是共用机,冒烟可随时、正式测量先查负载。

## 8. 待用户决定

1. 通道:选 B(socketpair 先行 + 同构信封 + 传输缝,R3 换 esc.v2)还是 A(等 R1 统一)?本窗口推荐 B。
2. 步 1–3 是否按本稿开工(11-07 稿 §6 第 1 条同一问题,一直没答)。
3. §4 两处与 11-07 稿不同的取舍(CSV 父进程写;dtype float64)听哪边。
4. JAXPBSA 侧两个文件谁写(§5 建议:MOLINK 窗口写、JAXPBSA 窗口审)。
5. A3 用哪张卡(到时先报计划表)。

## 未确认(ZCode 推断)

- "传输胶水约百行":按 11-07 稿 §2.5 的消息格式估的,没写过代码。
- esc.v2 的"大数组走原始 float64 附加帧"(`transport/protocol.py:94`–`127`)够装溶质坐标:引自 RUNTIME_DESIGN(子 agent 梳理),本窗口没读过 openmm-ES 源码。
- PDB 回读后半径一致:JAXPBSA 把它列为一次性检查,说明作者也认为有风险;本窗口没跑过。
- 拓扑对象目前靠 pickle 过进程(JAXPBSA 现状);换文件路径后 `System` XML 串不受影响(它本来就是字符串),受影响的只有 Topology 一项。
