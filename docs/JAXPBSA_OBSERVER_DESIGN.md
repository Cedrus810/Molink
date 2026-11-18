# JAXPBSA 在线 MM/PBSA 作为 `observer` + `sidecar` 接入 MOLINK（设计稿）

> **状态：Claude 起草（2026-11-07）；未经用户逐条审定，但已按它与 ZCode 稿实现 PoC（用户 11-15 安排）、验收、修复，2026-11-16 转正为 `molink/observer/`。** 原状态行"待用户审"已过时（2026-11-16 标注）。
> 对应 `docs/archive/docs/TODO.md` §4.2 的 T3。契约字段沿用 `docs/CONTRACT_v0.2.md`（用户 2026-10-29 说"加"）。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §1.1、§4.3、§5.2、§13 | "非同步必须标注"、Opaque 档、契约 v0.2 并入、"不要先写没有依据的抽象层" |
| `docs/CONTRACT_v0.2.md` 全文 | 本设计实现的就是它的 `observer` + `lagged` + `sidecar` + `python_callable`；§4.1 是 JAXPBSA 的例子 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.2 | manifest / 实例配置 / 绑定三样分开，本设计照搬这个分法 |
| `/home/ruigengji/JAXPBSA/docs/ONLINE_SCHEDULING.md` | 现有异步入口的用法、MPS、积压、退出语义；本设计要保持的行为 |
| `/home/ruigengji/JAXPBSA/jaxpbsa/online_async.py`、`_online_worker.py` | 现有实现：哪些是通用的胶水，哪些是 PBSA 专属 |
| `/home/ruigengji/JAXPBSA/ONLINE_PLAN.md` §0、§4 | 三条契约（网格不动、只动坐标、越界不静默）与"组合一致"测试 |
| `/home/ruigengji/JAXPBSA/CLAUDE.md` | JAXPBSA 的生产环境、GPU 使用规矩（4090 / 5090 只跑有决策后果的实验） |

## 0. 用户原话

- 2026-10-27："我们的runtime 要把他们沾到一起 别让我开发麻烦死"
- 2026-10-27："JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的。。。"
- 2026-11-07："是不是我们这个底座是不是准备接其他jax的玩意儿了"
- 2026-11-07："可以"（对"要我写 JAXPBSA 作为 observer + sidecar 接入 MOLINK 的设计稿吗？"）
- 2026-11-15："然后  常驻进程 resident 做  毕竟 jaxpbsa是 一个在线的 东西"；"然后我们的编译器 要求就是调整他和 正常md 的资源占用"

## 1. 已核实的事实

| 事实 | 出处 |
|---|---|
| （2026-11-07 时；**已过时**：2026-11-18 起有 `molink/runtime/`，`molink run` 可执行）MOLINK 现在只有同一步算力的进程内 C ABI 通路；通用作业 runtime 没写，`molink run` 是占位 | `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` §4.1；`docs/archive/docs/TODO.md` §2.5 |
| （2026-11-07 时；**已过时**：2026-11-18 R4 起认 v0.2 三种 kind）校验器只认 v0.1：`SUPPORTED_ABI = {"0.1"}`，`KNOWN_KINDS = {"force_provider"}`，非 `same_step` 一律报错 | `molink/manifest.py:14`、`:31`、`:184` |
| JAXPBSA 的异步入口 `AsyncPBSAReporter` 已经完整实现：子进程常驻、启动前设环境（关 JAX 预分配、限线程、MPS 限额与优先级）、MPS daemon 检查、有界队列（`max_pending`，满了报错或显式 `skip`）、错误在下次 poll / report / close 抛出、CSV 每帧 flush、共享单调时钟计时、`close(timeout)` 可重试、`weakref.finalize` 兜底 | `jaxpbsa/online_async.py` 全文；`docs/ONLINE_SCHEDULING.md` |
| 其中 PBSA 专属的只有三处：`_OnlineFactory`（`online_async.py:51`–`:71`）、`from_system`（`:219`–`:237`）、首帧溶质尺寸检查（`:316`–`:318`）；其余都是与算法无关的进程、队列、计时、关闭逻辑 | 同上，按函数逐个看过 |
| worker 用 JAXPBSA 自己的同步 `PBSAReporter` 做结果检查与写 CSV：`_record_result` 先按 `on_violation` 判违规（margin、收敛、SA），再写 CSV；`solver_iters` 是三元组，写盘时拆成 `iter_c / iter_r / iter_l` | `jaxpbsa/_online_worker.py:17`–`:47`；`jaxpbsa/online.py` `_record_result` |
| 父子进程之间用 `multiprocessing.connection` 传 pickle：创建时传可 pickle 的工厂对象（内含 System XML 与 OpenMM `Topology` 对象），每帧传 `(numpy 坐标, step, time_ps, 提交时刻)` | `online_async.py:187`、`:321` |
| 契约 v0.2 §2 定的原则（沿用 openmm-ES）：进程之间只传明确的数值 schema 加版本号，不传 pickle、tensor 或 JAX 对象；身份靠 `run_id` + `seq` + 单调版本号，不用 hash | `docs/CONTRACT_v0.2.md` §2 |
| JAXPBSA 自己的测试覆盖了：回调先返回、快照不被改、共享时钟、遗弃 reporter 的告警与排空、关闭超时可重试、积压两种策略、worker 失败传播、初始化失败传到父进程、违规在 worker 写盘、环境隔离与 MPS、worker 忙时 OpenMM 继续步进、真实分析器与同步入口一致 | `tests/test_online_async.py` 的 15 个测试函数名 |
| JAXPBSA 实测（4090，20 万步，MPS 30 %）：5000 步间隔 MD overhead 11.8 % → 3.9 % | `docs/ONLINE_SCHEDULING.md` 末段（RESULTS §18.23），本次未复测 |

## 2. 设计

### 2.1 范围

- **做**：`kind: observer` + `timing.policy: lagged` + `process.model: sidecar` + `adapter.type: python_callable`（框架 jax）这一种组合，同机同卡、一个 OpenMM `Simulation`、一个 worker 进程。
- **不做**：`periodic_update`、段循环、参数提交与版本号（那是 openmm-ES 的形态，另排）；`observer` + `segment_boundary` + `strict`（同步 reporter，JAXPBSA 已有 `PBSAReporter`）；多 walker、跨节点、ZeroMQ；joint checkpoint（契约 §4.1 写的是 `checkpoint: none, resume: fresh`）。

### 2.2 三样东西分开（照搬 `ABI_MODULE_LOADER_DESIGN.md` §2.2）

| 东西 | 谁写 | 什么时候定 | JAXPBSA 的例子 |
|---|---|---|---|
| **manifest** | 模块作者，随代码发布 | 发布时 | `kind: observer`；`timing.policy: lagged`；输入要溶质坐标、单位 Å、float64；输出记录字段及单位；入口 `jaxpbsa.molink_entry:build`；`env_before_start`；`resources.gpu.critical_path: false` |
| **实例配置** | 使用者（一次 MD 作业） | 建 reporter 时 | `interval_steps`、`max_pending`、`on_backlog`、溶质原子编号、输出路径、MPS 限额、分析器参数（System XML 路径、拓扑、配体局部编号、参考坐标、`pilot_coords_A` 等） |
| **每帧数据** | runtime | 每次报告 | 坐标、`step`、`time_ps`、提交时刻 |

- 契约 v0.2 §4.1 的例子把 `interval_steps`、`indices_file` 写在 manifest 里，这正是 `CONTRACT_v0.3_ES_DRAFT.md` G1 指出的"模块与作业配置没分开"。本设计按上表处理：manifest 里的 `timing` 只写 policy 与默认值，实例配置可以覆盖 `interval_steps`、`max_pending`、`on_backlog`，`atoms` 只在实例配置里给。

### 2.3 runtime 提供的东西（MOLINK 侧，纯 Python）

| 组件 | 做什么 | 来自 JAXPBSA 的哪段 |
|---|---|---|
| `molink.observer.ObserverReporter` | OpenMM reporter：按 `interval_steps` 报告；取坐标（`enforcePeriodicBox=False`）、切原子子集、按 manifest 换单位、检查有限值；入队后立刻返回；积压策略、`poll()`、`close(timeout)`、context manager、`weakref.finalize` 兜底 | `AsyncPBSAReporter` 除 PBSA 专属三处外的全部 |
| `molink.observer.launch_worker` | 按 manifest 的 `env_before_start` 与实例的线程数、MPS 设置组装环境，在子进程解释器启动前设好；MPS 请求时先查 daemon，查不到就在预热前报错 | `_worker_environment` |
| `molink._observer_worker` | 子进程入口：按入口字符串导入模块的 `build(config)`，拿到分析函数后循环处理帧；计时；把结果写进结果文件并回传父进程 | `_online_worker.run` |
| 结果文件 | 每个结果写一行、立刻 flush；列 = manifest `outputs.records.fields` 的顺序 + runtime 列（见 §2.6）；另写一个 `<输出>.meta.json` 标注 policy、间隔、manifest 名与版本、worker 环境 | `PBSAReporter` 的 CSV 部分；契约 §3.3 标注规则 |
| 校验器 | `manifest.py` 认 `abi_version: "0.2"` 的 `observer` 这一种组合：必填字段、`timing.policy` 与 kind 的组合表；其他 v0.2 组合仍报"未支持" | 契约 §7（只做 observer 这一行） |

### 2.4 模块提供的东西（JAXPBSA 侧）

一个入口函数，契约 §3.5 的 `entry`：

```python
# jaxpbsa/molink_entry.py（新文件，JAXPBSA 侧）
def build(config: dict):
    """在 worker 里调用一次。config = 实例配置里的 "module" 部分（纯 JSON）。
    返回 analyze(coords_A: np.ndarray[N,3] float64) -> dict。"""
    system = XmlSerializer.deserialize(open(config["system_xml"]).read())
    topology = PDBFile(config["topology_pdb"]).topology
    analyzer = OnlineMMPBSA(system, topology, np.load(config["solute_idx"]), ...)   # 照旧建网格、编译、预热
    margin_flag = ...                                                                  # 同 PBSAReporter 的默认
    def analyze(coords_A):
        out = analyzer(coords_A)
        it = out.pop("solver_iters")
        out.update(iter_c=it[0], iter_r=it[1], iter_l=it[2])
        out["flag"] = violation_reason(out, margin_flag)   # 没问题时为 None；与 PBSAReporter._violation 同一逻辑
        return out
    return analyze
```

- 返回的字典只放标量（int / float / bool / str / None）。字段名与单位必须和 manifest `outputs.records.fields` 对得上，多出或缺少的字段由 runtime 报错（第一帧就查）。
- 违规由模块判断（margin、收敛、SA 都是 PBSA 专属），通过 `flag` 字段告诉 runtime；`on_violation: raise | flag` 的策略由 runtime 执行（flag：记数、首次打印、照常写盘；raise：报错并在下次 poll 抛出）。
- 首帧溶质尺寸检查（抓 nm / Å 搞错）：runtime 不知道"参考尺寸"，改为模块在 `build` 时把参考坐标的尺寸放进返回的元数据，runtime 第一帧比较。具体写法实施时定，行为与现在一致。

### 2.5 进程间传什么（按契约 v0.2 §2：不传 pickle）

- **创建时**：父进程发一条 JSON：`{"molink_observer": 1, "run_id": …, "entry": "jaxpbsa.molink_entry:build", "config": {…}, "fields": [...]}`。`config` 里只有路径和数值，所以 JAXPBSA 要从"传 OpenMM 对象"改成"传文件路径"（System XML、拓扑 PDB、编号与坐标的 `.npy`）。这些文件放在作业目录里，由 JAXPBSA 侧提供一个小函数从现有对象写出来。
- **每帧**：一段 JSON 头（`seq`、`step`、`time_ps`、`submitted`、坐标形状与 dtype）加原始 float64 字节。
- **回传**：JSON（结果字段 + runtime 计时字段），或 `{"error": traceback 文本}`。
- 传输仍用 socketpair，子进程用 `subprocess.Popen` 以新解释器启动（不 fork 已有 CUDA Context），这两点与 JAXPBSA 现在相同。
- `molink_observer` 是这份消息格式的版本号，变了就加 1，不用 hash。

### 2.6 标注与计时（契约 §3.3）

- 每行带 runtime 列：`step`、`time_ps`（快照时刻）、`collected_at_step`（父进程收到结果时的 MD 步数）、`analysis_s`、`queue_wait_s`、`latency_s`、`flag`。前六个的含义与 JAXPBSA 现在的 CSV 相同；`collected_at_step` 是新加的，对应契约要求的 `produced_at_step`。
- `<输出>.meta.json`：`kind`、`policy: lagged`、`interval_steps`、`max_pending`、`on_backlog`、manifest 名与版本、`worker_config`（与现在的 `reporter.worker_config` 同一组环境变量）。
- 计时用 `CLOCK_MONOTONIC`，与 JAXPBSA 现在相同。

### 2.7 用法

```python
from molink.observer import ObserverReporter

with ObserverReporter("jaxpbsa/molink_manifest.yaml", instance="job/pbsa_instance.json") as rep:
    sim.reporters.append(rep)
    sim.step(production_steps)
```

`instance` 也可以直接给字典。

### 2.8 和现有入口的关系（两条腿）

`AsyncPBSAReporter` 与同步 `PBSAReporter` 保留不动，MOLINK 通路是新增的另一条入口，两条并存，直到对照（§4 A2、A3）都过、并由用户决定以后再谈去留。JAXPBSA 正在做论文收尾（`docs/PAPER_CLOSEOUT_20261106.md`），现有入口和已有结果不应受影响。

## 3. JAXPBSA 侧要加的东西（不改现有文件）

1. `jaxpbsa/molink_entry.py`：§2.4 的 `build`，加一个把现有对象写成实例文件的辅助函数。
2. `jaxpbsa/molink_manifest.yaml`：契约 §4.1 的那份，`interval_steps` 等挪成默认值（§2.2）。
3. 不改 `online.py`、`online_async.py`、`_online_worker.py`，不改任何方法与默认参数（JAXPBSA `CLAUDE.md`：主工程冻结在 `main` 3737870）。

## 4. 实施步骤与验收

| 步 | 做什么 | 验收 | 机器 |
|---|---|---|---|
| 1 | 校验器认 v0.2 `observer` 组合 | 契约 §4.1 的 manifest 校验通过；把 policy 改成 `same_step` 或 kind 改成 `periodic_update` 时报错；v0.1 的单测全部照旧通过 | 无 GPU |
| 2 | `ObserverReporter` + worker + 结果文件 | 用一个 CPU 上的假分析函数，把 JAXPBSA `tests/test_online_async.py` 里与算法无关的 14 个行为测试照搬一遍（回调先返回、快照不被改、共享时钟、遗弃告警与排空、关闭超时可重试、积压两种策略、失败传播、初始化失败、违规写盘、环境隔离与 MPS、关闭超时参数检查、worker 忙时 OpenMM 继续步进），OpenMM 用 Reference 平台 | 181，无 GPU |
| 3 | JAXPBSA 入口 | `build` 返回的分析函数与 `OnlineMMPBSA.__call__` 在同一帧上逐字段相同 | 181 冒烟 |
| A2 | 数值对照 | 同一组已保存的帧，MOLINK 通路写出的结果与 JAXPBSA 同步 `PBSAReporter` 逐列比较，比较方式沿用 JAXPBSA `test_real_analyzer_in_child_matches_synchronous_result` | 181 冒烟（2080 Ti） |
| A3 | 开销对照 | 用 JAXPBSA 的 `scripts/online_overhead.py` 的设置，MOLINK 通路与 `AsyncPBSAReporter` 交替跑，报两边的 ns/day、`max_latency_s`、`drain_s` 与重复间的范围；不设通过线 | 大卡，先报计划表 |
| A4 | 接入工作量 | 记下 JAXPBSA 侧新增的行数（入口 + manifest），对比现在 `online_async.py` + `_online_worker.py` 的行数 | 无 |

- 步 1–3、A2 都是冒烟规模；A3 是正式实验。
- A4 是论文定位稿 §3.2 "开发成本"要的那类证据。

## 5. 风险

- **只有一个使用者**：现在只有 JAXPBSA 用这套 observer runtime。ARCH §13 说不要先写没有依据的抽象层。这里的依据是开发成本（用户的目标），不是性能；第二个使用者（openmm-ES 的 sidecar、将来的 JAX MLP 读数）出现之前，runtime 只按 JAXPBSA 实际用到的功能写。
- **改传文件路径**：JAXPBSA 现在直接传 OpenMM 对象，改成传文件会多一步写文件。拓扑从 PDB 读回来，与原 `Topology` 对象在 `assign_radii` 上是否给出相同半径，要在步 3 查（ONLINE_PLAN S1 的第 2 条一次性检查就是比这个）。

## 6. 待用户决定

1. 本设计（§2、§3）可以照做吗？
2. JAXPBSA 侧的两个新文件（§3）由谁写：本窗口写进 JAXPBSA，还是交给 JAXPBSA 自己的窗口。
3. A3 用哪张卡：JAXPBSA 规定 4090 / 5090 只跑有决策后果的实验；没有 40 系卡时只能用 5090（fulda）。到 A3 时再报计划表。

## 未确认（Claude 推断）

- 两条腿并存（§2.8）是比照用户对 openmm-ES 的决定（2026-11-02："我可以叫他做增量 啊 保持两条腿即兼容性"）推出来的，用户没有对 JAXPBSA 说过。
- 去掉 pickle 后，每帧 JSON 头加原始字节的开销与现在的 pickle 相比，推测在溶质坐标这个量级（几千原子 × 3 × 8 字节）上可以忽略；没测。
- 不跑 ZeroMQ / `esc.v2`：契约 §8 第 3 条（消息层是否整体搬进 MOLINK）仍待用户定；本设计只用本机 socketpair，不依赖那个决定。
- 首帧尺寸检查改由模块给参考尺寸（§2.4 末条）：具体接口实施时定。
