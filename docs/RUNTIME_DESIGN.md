# MOLINK 通用作业 runtime（段循环、worker 进程、背压、联合 checkpoint）设计草稿

> **状态（2026-11-18 整理）：R0 用户审过；R1 / R2 / R4 与统一入口已实施（见下方进度块）；R3 推迟、R5 归 openmm-ES 窗口。** 原状态行"Claude 起草（2026-11-11），待用户审"已过时。
> 契约语义沿用 `docs/CONTRACT_v0.2.md`（用户 2026-10-29 说"加"）；本稿回答"按契约干活的 runtime 怎么来"。
> **R0（§7 接口定稿）用户 2026-11-11："可以 先 落盘"。**
> **用户决定（2026-11-11）："从 openmm-ES 提取通用部分 才是我们 这个基坐吧。。。"** —— 采用 §3：不另写一套，把 openmm-ES 已经跑通的通用部分提到 MOLINK。这同时回答了契约 v0.2 §8 第 3 条（esc.v2 消息层搬进 MOLINK，由 MOLINK 统一提供）。
>
> **进度（2026-11-18，ZCode 施工）：R1 / R2 / R4 已完成，`molink run` 统一入口已落地**（测试 184 passed，
> 含协议回归 / strict==local 逐位 / 崩溃重放 / D4 背压上界）。出处账与逐文件 sha256：
> `molink/runtime/EXTRACTION.md`；给 openmm-ES 窗口的交接见同文件末节。两个用户决定（2026-11-18）：
> **R3 推迟**——observer 保留 socketpair 轻量通道，`channel.py` 的替换缝原样保留，esc.v2 只服务段循环 /
> periodic_update；**R2 按快照提取**——openmm-ES 正被另一窗口活跃修改，逐文件 sha256 存证，漂移留给 R5
> 对账。R5 未动（归 openmm-ES 窗口，用户同意后做）。§6 第 4 条的原顺序（R0→R1→R3→R2→R4→R5）实际执行为
> R1→R4→R2→统一入口（R3 推迟所致），用户批准。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `docs/CONTRACT_v0.2.md` 全文 | 三种 kind、timing、process、resources、lifecycle、startup 的语义；§5 是 runtime 按 kind 要做的事 |
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §1.1、§13 | "非同步必须标注"；不先写没依据的抽象层 |
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | observer 这一种的单独设计稿（待审）；本稿把它放进同一个 runtime |
| `docs/JAX_MLP_DESIGN.md` | 第三个使用者；它基本不需要本 runtime（§2.3） |
| `/home/ruigengji/openmm-ES/docs/physics_contract.md` §3、§4 | 段边界提交、版本号、strict / async 的定义 |
| `/home/ruigengji/openmm-ES/docs/protocol.md` | sidecar 消息层 esc.v2（信封、ACK、PREPARED→COMMITTED、重放、背压上界） |
| `/home/ruigengji/openmm-ES/src/om_sampling/runtime/openmm_torchforce.py:623`–`:1416` | `SegmentRunner` / `SidecarRunner`：现成的段循环与联合 checkpoint |
| `/home/ruigengji/openmm-ES/src/om_sampling/runtime/sidecar_client.py`、`transport/`、`sidecar/` | MD 侧客户端、传输层、worker 与方法接口 |

## 0. 用户原话

- 2026-10-27："你看我们还有JAXPBSA  和   openmm-ES  这种算法 等人   我想加进去调度都麻烦 所以整了一套 这个runtime  方便我往里更新算法"
- 2026-10-27："总而言之 就是 我们的runtime 要把他们沾到一起 别让我开发麻烦死 同意吧"
- 2026-10-27："JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的。。。"
- 2026-10-29："我们最后 就只剩下 MOLINK 这个项目了"；"openmm_kokkos 搬过去 剩下的暂时不管。。 那是未来计划"
- 2026-11-02："cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"
- 2026-11-02："我可以叫他做增量 啊 保持两条腿即兼容性"
- 2026-11-11（对"往通用 runtime 走缺的大功能：段循环、观测量、独立 worker 进程、背压、联合 checkpoint……"）："是的  准备  这些 然后 准备 jax 哪些玩意儿 我们是不是可以 给他   写设计草稿了"

## 1. 事实

### 1.1 MOLINK 现状

| 事实 | 出处 |
|---|---|
| `molink run` 是占位；没有段循环、worker、背压、checkpoint 协调 | `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` §4.1 |
| 校验器只认 v0.1、只认 `force_provider`、非 `same_step` 一律报错 | `molink/manifest.py:14`、`:31`、`:184` |
| 同一步的力通路（`MOLINKForce("abi.module")`、全局参数、表格、邻居表）已齐，openmm-ES 已在用 | `docs/ABI_MODULE_LOADER_DESIGN.md`、`docs/NEIGHBOR_LIST_DESIGN.md` |

### 1.2 openmm-ES 已实现的（本窗口抽查过 3 处，其余为子 agent 读源码的梳理，**未逐条核实**）

已抽查：
- 段循环 `SegmentRunner._run`：段边界固定在 `start_step + k·n` 的网格上，`integrator.step(n)` 后核对步数、跑边界、按 `checkpoint_every` 写 checkpoint（`runtime/openmm_torchforce.py:1005`–`:1023`）。
- sidecar 方法接口只有 `on_sample`、`prepare(step)`、`on_commit`、`state()` / `load()`（可选 `summary`、`new_hills`），状态是纯 JSON（`sidecar/methods/__init__.py:1`–`:11`）。
- MD 侧客户端 `sidecar_client.py` 不依赖 torch / OpenMM（文件头）。

未核实（子 agent 梳理，附它给的位置）：
- 边界顺序：读坐标 → float64 读数 → 写 colvar → 写轨迹帧 → 提交（只改变了的参数）→ 版本号 +1 → 写 `bias_versions.jsonl`（`openmm_torchforce.py:907`–`:917`、`:990`–`:993`）。
- sidecar 边界：发 `CV_SAMPLE`；strict 等 `RESULT(b)` 再提交，async 提交最新到达的，表格方法（MetaD）用 lag-1（先 `step(1)` 再提交）以对齐 PLUMED 的沉积时序（`:1275`–`:1335`）。
- 消息层 esc.v2：ZeroMQ ROUTER / DEALER，本机 abstract IPC；信封 `run_id / walker_id / session / seq / step`；收到即 ACK；MD 保留待确认消息直到 `CHECKPOINT_DONE`，重连后整段重放；不用 hash（`transport/protocol.py`、`transport/zmq.py`、`sidecar_client.py`）。
- 进程：`subprocess.Popen` 起 worker、`start_new_session`、启动前设线程数环境变量；崩溃后最多重启 `max_relaunches` 次（`sidecar/process.py:35`–`:52`、`sidecar_client.py:195`–`:209`）。
- 背压：async 下 sidecar 落后超过 K 个 checkpoint 时 MD 在 checkpoint 处等，从不丢消息（`openmm_torchforce.py:1366`–`:1380`；protocol.md 给了上界）。
- 联合 checkpoint：发 `CHECKPOINT` → strict 等 `CHECKPOINT_DONE`（sidecar 状态随消息回来，sidecar 自己不写 checkpoint 文件）→ 写 MD 的 `.chk` 与 `state.json`（后台线程、临时文件改名）；`identity.json` 逐字段比对，不用 hash；strict 下崩溃重放逐位相同。
- 通用与方法专用的分界：段循环、checkpoint / identity / 截断、传输层、客户端、进程管理、日志存储、worker 骨架、多 walker 启动器是通用的；MetaD / OPES / eABF / string / schedule 是方法。**通用部分里漏进了方法代码**：runner 写死了 `self.metad`、`lag = 1 if metad`、`pace == n*stride` 的检查、string / eabf 的辅助字段、`check_inside`；worker 引用了 MetaD 的出界异常并特判 `hills`（`openmm_torchforce.py:1094`–`:1118`、`:1153`–`:1158`、`:1281`；`sidecar/worker.py:41`、`:95`、`:271`、`:317`–`:323`）。

### 1.3 JAXPBSA 已实现的

`AsyncPBSAReporter`：常驻 worker（`subprocess`、启动前设环境、关 JAX 预分配、MPS 限额与检查）、有界队列（满了报错或显式 skip）、错误延迟抛出、每帧落盘、共享单调时钟计时、可重试的关闭（`JAXPBSA/jaxpbsa/online_async.py`；本窗口 11-07 读过全文）。传输是 socketpair + pickle。

## 2. runtime 是什么

### 2.1 三层

| 层 | 做什么 | 与方法 / 框架无关？ |
|---|---|---|
| **作业循环** | 段网格上推进 `step(n)`；边界钩子（读快照、换单位、交给模块、提交、记版本）；checkpoint / identity / 续跑 / 日志截断 | 是 |
| **worker 通道** | 起进程（环境在解释器启动前设好、MPS / 预分配等资源设置）；消息层（信封、序号、ACK、重放）；崩溃重启；背压；联合 checkpoint | 是 |
| **插件接口** | 方法（sidecar 侧：`on_sample` / `prepare` / `on_commit` / `state` / `load`）；提交落点（全局参数、表格；经 TorchForce、CustomCVForce 或 MOLINKForce）；观测（`analyze(frame) -> record`） | 每个方法 / 框架一个实现 |

契约 v0.2 §2 的三层（契约 / runtime / 适配器）与此一致：上两层是 runtime，第三层是适配器与方法。

### 2.2 三个使用者落在哪

| 使用者 | kind / timing / process | 用 runtime 的哪部分 |
|---|---|---|
| openmm-ES 路径 A / B、eABF、多 walker | `periodic_update` / `segment_boundary`（strict / async，lag 0 / 1）/ `in_process` 或 `sidecar` | 全部三层；方法留在 openmm-ES |
| JAXPBSA 在线 MM/PBSA | `observer` / `lagged` / `sidecar` | worker 通道 + 观测接口；不需要提交与版本号 |
| JAX MLP | `force_provider` / `same_step` / `in_process` | 几乎不需要：走 `abi.module`（`docs/JAX_MLP_DESIGN.md`）；最多用到 `startup`（常驻进程） |

### 2.3 runtime 不做的

- 不管同一步的力（那是 `MOLINKForce` 插件）。
- 不懂任何采样方法的数学（留在方法插件，CV 归 openmm-ES，用户 2026-11-02）。
- 不跨节点、不做 CUDA IPC 数据面（契约 v0.2 §6）。

## 3. 代码从哪来：提取，不重写

**建议**：把 openmm-ES 的通用部分移到 MOLINK 的 Python 包（`molink/runtime/`），openmm-ES 改为从 MOLINK 导入，方法与力的构造留在 openmm-ES。理由：
- 这些代码已经有续跑逐位、崩溃重放、背压上界的测试与文档（`physics_contract.md`、`protocol.md`），重写一遍只会重新踩坑。
- 用户的目标是"我们最后 就只剩下 MOLINK 这个项目了"，底座放在 MOLINK、方法放在各项目，与"cv 应该丢给 openmm-ES"一致。
- 两条腿：移过来之后 openmm-ES 的测试必须全部照旧通过；移动期间 openmm-ES 保留自己的副本，切换由对方在测试通过后做（照 2026-11-02 "保持两条腿"的做法）。

提取时要做的改动（只改通用部分的接口，不改行为）：

| 现在 | 改成 |
|---|---|
| runner 写死 `metad`、`lag`、`pace` 检查、string / eabf 字段、`check_inside` | 方法通过声明告诉 runner：要几步滞后（`lag`）、更新步幅、要记哪些辅助字段、边界前要不要检查出界（契约 `timing` 字段已有 `segment_steps` / `update_stride` / `mode`，补 `lag`） |
| worker 引用 MetaD 的出界异常、特判 `hills` | 方法自己的异常类型与附加日志通过方法接口的可选钩子交出 |
| 读数用 openmm-ES 的 CVSet（TorchScript）在 float64 下算 | 读数作为插件接口：runner 只给坐标 / 盒子，读数函数由使用者提供 |
| 提交落点是 openmm-ES 的 `PathABias` / `PathBMetaD` 等 | 提交接口：`set_globals(dict)`、`set_tables(dict)`，由力的适配器实现（TorchForce、CustomCVForce、MOLINKForce 各一个） |

JAXPBSA：observer 这一种在 `JAXPBSA_OBSERVER_DESIGN.md` 里设计的是本机 socketpair。并入本 runtime 后有两种选法（§6 第 3 条）：
- 用同一个 esc.v2 通道（统一，但对 observer 偏重：它不需要提交与重放）；
- observer 保留轻量通道，只共用进程启动、环境设置、背压与日志部分。

## 4. 实施步骤与验收

| 步 | 做什么 | 验收 | 谁 |
|---|---|---|---|
| R0 | 接口定稿：三层的接口与契约字段补充（`lag`、读数与提交接口）写成文档。**§7，用户 2026-11-11："可以 先 落盘"** | 用户审 ✓ | 本窗口 |
| R1 | 移传输层、客户端、进程管理、日志存储到 `molink/runtime/`（行为不变） | openmm-ES 相关测试改为导入 MOLINK 版本后全部照旧通过（无 GPU 的部分在 181 CPU 上） | 本窗口移代码；openmm-ES 窗口在自己那边跑测试 |
| R2 | 移段循环与联合 checkpoint，去掉方法代码（§3 表） | 同上，加 strict 续跑逐位、崩溃重放 | 同上 |
| R3 | JAXPBSA observer 接到 R1 / R2 的通道 | `JAXPBSA_OBSERVER_DESIGN.md` §4 的验收 | 本窗口；JAXPBSA 侧文件谁写待定 |
| R4 | 校验器认 v0.2 的三种组合 | 契约 §4 的例子都能校验；v0.1 单测照旧 | 本窗口 |
| R5 | openmm-ES 切到 MOLINK 的 runtime，删掉自己的副本 | 他们的全部测试 | openmm-ES 窗口，用户同意后 |

> **完成情况（2026-11-18）：R1 ✓、R2 ✓、R4 ✓、统一入口（`molink run`，§7.2 落位全部就绪）✓；R3 推迟
> （用户 2026-11-18：observer 保留 socketpair）；R5 未动。** R1/R2 的 molink 侧回归 = 移植的 openmm-ES 测试
> （`tests/runtime/`：协议回归、strict 续跑逐位、崩溃重放、多 walker、D4 背压上界，全部通过）；R1/R2 的最终
> 验收（openmm-ES 侧改导入跑他们的测试）仍按本表归 openmm-ES 窗口。R4 验收照本行达成（契约 §4 四个例子
> 全部通过校验，v0.1 单测不动）。

R1、R2 是搬代码，不加功能；每步的回归由 openmm-ES 的现有测试判定，不另设判据。

## 5. 风险

- **openmm-ES 正在快速开发**（几乎每天加模块、改 runner）。提取期间两边会分叉。缓解：先移最稳定的传输层与客户端（R1），段循环（R2）等 openmm-ES 那边一个相对静止的时点再移，并事先和对方窗口约好。
- **抽象过早**：observer 只有 JAXPBSA 一个使用者；`periodic_update` 只有 openmm-ES 一个使用者。提取的依据是"已经有一个完整实现在跑"，不是预期需求；不为没有使用者的情形加接口（ARCH §13）。
- **改别人的代码**：openmm-ES 的文件由它自己的窗口维护。本窗口不直接改 openmm-ES 的代码；需要对方改的，写清楚交给对方（全局规则：别的 AI 的工作不擅自改动）。

## 6. 待用户决定

1. ~~runtime 走"从 openmm-ES 提取"还是"在 MOLINK 另写"。~~ **已定：提取**（用户 2026-11-11："从 openmm-ES 提取通用部分 才是我们 这个基坐吧。。。"）。
2. 提取的分工：本窗口移代码、openmm-ES 窗口在他们那边跑测试并最终切换（R5）。（Claude 按 §5"改别人的代码"一条这样安排，用户没有另说；对方的约束问过后补在这里。）
3. ~~JAXPBSA observer 用统一的 esc.v2 通道，还是保留轻量通道只共用进程与背压部分（§3 末）。~~ **已定（用户 2026-11-18）：推迟 R3，observer 保留 socketpair 轻量通道**；`molink/observer/channel.py` 的替换缝保留，esc.v2 只服务段循环 / periodic_update。R3 何时开工另议。
4. ~~先后顺序：R0 → R1 → R3（JAXPBSA，最早见到"接入胶水变少"的证据）→ R2 → R4 → R5。~~ **实际执行（用户 2026-11-18 批准）：R1 → R4 → R2 → 统一入口；R3 推迟、R5 归 openmm-ES 窗口。**

## 7. R0：接口定稿（2026-11-11，本窗口读 openmm-ES 源码后写；**用户审过："可以 先 落盘"**）

依据：本窗口自己读了 `runtime/openmm_torchforce.py:623`–`:1210`（`SegmentRunner` 全部、`SidecarRunner` 前半）、`sidecar/methods/__init__.py`、`sidecar_client.py` 文件头；其余文件只看了行数。`openmm_dev` 里有 `pyzmq` 27.2.0（`ls site-packages`）。

### 7.1 第一原则：文件与协议格式一字不改

提取前后 `colvar.dat`、`bias_versions.jsonl`、`state.json`、`identity.json`、`sidecar_sync.jsonl`、checkpoint 文件名与写入顺序、esc.v2 消息都保持原样。这样 openmm-ES 已有的输出可以跨这次切换续跑，验收也简单：同一输入，切换前后输出逐字相同（除时间戳）。

### 7.2 搬哪些（R1 / R2）

| openmm-ES 现在 | MOLINK 里 | 行数 | 步 |
|---|---|---|---|
| `transport/protocol.py`、`transport/zmq.py` | `molink/runtime/transport/` | 154 + 77 | R1 |
| `runtime/sidecar_client.py` | `molink/runtime/client.py` | 272 | R1 |
| `sidecar/process.py` | `molink/runtime/process.py` | 86 | R1 |
| `sidecar/state_store.py` | `molink/runtime/state_store.py` | 202 | R1 |
| `runtime/trajectory.py` | `molink/runtime/trajectory.py` | 119 | R2 |
| `SegmentRunner`（`openmm_torchforce.py:623`–`:1023`） | `molink/runtime/segment.py` | 约 400 | R2 |
| `SidecarRunner`（`:1026`–`:1416`） | `molink/runtime/sidecar_runner.py` | 约 390 | R2 |
| `sidecar/worker.py`、`sidecar/multi.py` 的骨架 | `molink/runtime/worker.py`、`multi.py` | 516 + 411 | R2 |
| `runtime/multiwalker.py` | `molink/runtime/multiwalker.py` | 132 | R2 |

不搬：`sidecar/methods/*`（MetaD / OPES / eABF / string / schedule…）、`PathABias` / `PathBMetaD` / `PathBEABF` / `PathAMolink` 等力的构造、CV / bias 的 spec 与读数图。它们留在 openmm-ES，经 §7.3 的接口接上。

### 7.3 runner 对使用者要的东西（从现在的代码里读出来的，不新增）

`SegmentRunner` 现在通过 `self.bias`（`PathABias`）用到的，整理成三个接口：

```python
class Readout:                      # 读数: 边界上从 State 算 CV(float64)
    cv_names: list[str]
    cv_units: list[str]
    def values_from_state(self, state) -> list[float]: ...          # 现: bias.cv_values_from_state
    # 可选(现: SidecarRunner.aux = metad, metric_source = bias)
    def aux_from_state(self, state) -> list[float]: ...             # eABF 的 lambda
    def metric_from_state(self, state) -> list[list[float]]: ...    # string 方法

class CommitTarget:                 # 提交落点: 由力的适配器实现(TorchForce / CustomCVForce / MOLINKForce 各一个)
    def parameters(self, context) -> dict[str, float]: ...         # 现: bias.parameters
    def set_parameters(self, context, values: dict) -> None: ...   # 现: bias.set_parameters
    tables: dict[str, object]                                      # 现: metad.values(只有一张表时)
    def set_table(self, context, name: str, values) -> None: ...   # 现: metad.set_values

class Identity:                     # 续跑身份里属于使用者的那几节(现: cvs / biases 两节), runner 只加 run / platform
    def identity_sections(self) -> dict[str, dict]: ...
```

- 本地日程（`bias.scheduled_values(step)`，路径 A 不经 sidecar 时）作为可选的第四个接口 `LocalSchedule.values(step) -> dict`。
- `identity.json` 的结构不变：openmm-ES 的实现返回 `{"cvs": …, "biases": …}`，runner 照旧加 `run`、`platform`。

### 7.4 方法声明（替掉 runner / worker 里写死的方法代码）

```python
@dataclass
class MethodSpec:                   # MD 侧 runner 需要知道的, 由方法提供
    name: str
    lag: int = 0                    # 1: 先 step(1) 再提交(现: lag = 1 if metad)
    modes: tuple = ("strict", "async")   # string 方法只能 strict(现: 写死在 runner 里)
    update_stride_rule: Callable | None  # 例: MetaD 要求 pace == n * stride(现: 写死)
    boundary_check: Callable | None      # 例: MetaD 的 check_inside(现: 写死在 _boundary 里)
    version_summary: Callable | None     # 版本日志里表的摘要(现: rec["tables"] = summary)
```

worker 侧（方法插件接口本身不变：`on_sample` / `prepare` / `on_commit` / `state` / `load`，可选 `summary` / `new_hills` / `on_round` / `per_walker_targets`）：
- 方法自己的异常改为继承 MOLINK 的 `MethodError`（现：worker 引用 MetaD 的 `CVOutsideGridError`）。
- `hills` 的特判改为通用的"附加日志"钩子：方法返回 `{日志名: 记录列表}`，worker 照写（现：特判 `new_hills` → `hills.jsonl`，`OPES` 的 kernel 也走这条）。文件名与内容不变。

### 7.5 观测量（R3，JAXPBSA）

- 走同一条 esc.v2 通道（用户"基座"；§6 第 3 条 Claude 倾向，R3 前确认）。observer 不提交、不需要版本号；它用 esc.v2 已有的"大数组走原始 float64 附加帧"（`transport/protocol.py:94`–`:127`，子 agent 给的位置）传溶质坐标。
- worker 侧插件接口：`build(config) -> analyze(coords) -> record`（`JAXPBSA_OBSERVER_DESIGN.md` §2.4），记录照该设计稿 §2.6 落盘。
- 需要的新消息类型（如 `FRAME` / `RECORD`）在 R3 设计时定；esc.v2 加消息类型要改 `protocol.md`，与 openmm-ES 约定版本号。

### 7.6 R1 的验收（只搬不改）

- openmm-ES 的 `transport/`、`sidecar_client.py`、`process.py`、`state_store.py` 改成从 `molink.runtime` 导入（openmm-ES 侧留一层同名转发，或直接改 import，由对方选）。
- openmm-ES 现有测试中用到这几部分的，全部照旧通过；一次 strict 带 sidecar 的短跑 + 崩溃重放，与切换前输出逐字相同（除时间戳）。不另设判据。

## 未确认（Claude 推断）

- §1.2 中"未核实"的各条：来自子 agent 读 openmm-ES 源码的梳理，本窗口只抽查了 3 处。
- "提取比重写省事、风险小"：依据是 openmm-ES 已有的测试与文档覆盖；没有估过工作量。
- JAXPBSA 用 esc.v2 是否"偏重"：没量过 esc.v2 的每条消息开销；JAXPBSA 每 5000–25000 步一帧，量级上应可忽略。

## R5 对接后 openmm-ES 提的接口建议（2026-11-20，openmm-ES 窗口 openmm-es-6c 告知；未改，待用户定）

openmm-ES 的结论：R2 对接没发现 `molink.runtime` 的 bug。下面三处让它们只能绕着写（它们的原话大意，本窗口未复查代码）：
1. `segment.SegmentRunner`：aux / metric_source 靠 `hasattr(readout, "aux_from_state" / "metric_from_state")` 自动打开；
   openmm-ES 的 PathABias 本来就有 `metric_from_state`（只有 string 方法要用），只好在 `__init__` 之后直接设
   `self.aux` / `self.metric_source`。建议：改成显式开关，或者由 `MethodSpec` 声明（如 `needs_metric` / `aux`）。
2. `sidecar_runner.SidecarRunner._connect` 写死了 `SidecarProcess(self.config, …)`，没地方注入"worker 配置的生产方"；
   openmm-ES 只能在 `_connect` 里临时把 `self.config` 换掉，否则 `config.resolved.yaml` 会混进 worker 键。
   建议：加钩子，如 `process_factory`，或 `worker_config(config) -> dict`。
3. `multiwalker.run_walkers` 直接 dump `config.to_dict()`，问题同 2。
提醒：用替换 `SegmentRunner._checkpoint` 做故障注入的测试，R2 之后要替换 `molink.runtime.segment.SegmentRunner` 才生效。
注意：openmm-ES 现在直接用这些模块（R1 + R2），任何改动先通知 openmm-ES。
