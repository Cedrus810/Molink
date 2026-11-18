# MOLINK 模块契约 v0.2

> **状态：Claude 起草（2026-10-29），用户审阅后说"加"（2026-10-29），已并入设计稿 ARCH §5.2。**
> §8 列的三件事仍待用户决定；文中标"假设""没测过"的地方（JAX MLP 形态、`local_copy` 是否更快）仍是假设。
> 对应 `docs/archive/docs/TODO.md` §4.2 的 T1（种类与时序）+ T2（进程与框架）。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §1.1、§4.3、§5、§5.1 | v0.1 契约本体；§1.1 允许"标注过的"非同步，§4.3 的 Opaque 档 |
| `docs/archive/docs/TODO.md` §1、§2 | 用户原话；已核实事实与"为什么接不进来"对照表（§2.5），本草案逐条回应那张表 |
| `/home/ruigengji/openmm-ES/docs/physics_contract.md` §3、§4 | 段边界提交、版本号、strict / async-lagged 的现成定义，本草案直接沿用 |
| `/home/ruigengji/openmm-ES/docs/protocol.md` §1–§3 | sidecar 消息信封（run_id / seq / ACK / PREPARED→COMMITTED） |
| `/home/ruigengji/JAXPBSA/docs/ONLINE_SCHEDULING.md` | 迟到分析、MPS、JAX 预分配、背压的现成做法 |
| `experiments/2026-10-27_startup_breakdown/RESULTS.md` | 启动成本实测，§3.9 的依据 |

## 0. 依据：用户原话（2026-10-27，全文见 `docs/archive/docs/TODO.md` §1）

- "我们的runtime 要把他们沾到一起 别让我开发麻烦死"
- "JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的"
- "这是未来 计划（慢慢来  所以要通用 runtime"
- "计算集群上面 全都是冷。。。 然后大量io ……（而且有时候是反复启动"

## 1. 什么叫"通用"：四个检验用例

契约必须能用**同一组字段**写出下面四个模块，且字段里不出现任何框架类型。写不出来，就说明契约不够通用。

| 用例 | kind | timing | process | adapter | 现状 |
|---|---|---|---|---|---|
| Tool S（harmonic，v0.1 示例） | `force_provider` | `same_step` | `in_process` | `native_c_abi` | v0.1 已能写 |
| JAX MLP（未来，**假设形态**） | `force_provider` | `same_step` | `in_process` | `python_callable`（jax） | 还没有代码 |
| openmm-ES 路径 A（umbrella / schedule） | `periodic_update` | `segment_boundary` strict | `in_process` | `openmm_force`（TorchForce） | v0.1 写不出 |
| openmm-ES 路径 B MetaD + sidecar | `periodic_update` | `segment_boundary` strict 或 async_lagged | `sidecar` | `openmm_force`（CustomCVForce 表格） | v0.1 写不出 |
| JAXPBSA online | `observer` | `lagged` | `sidecar` | `python_callable`（jax） | v0.1 写不出 |

## 2. 三层分工

| 层 | 管什么 | 换框架时 |
|---|---|---|
| **契约（manifest）** | 模块怎么挂到 MD 上：种类、时序、数据进出、进程、资源、生命周期、启动 | 不改 |
| **runtime** | 按契约干活：驱动段循环、读快照、提交参数、排队与背压、启动 worker、仲裁 GPU、协调 checkpoint、启动与环境搬运 | 不改 |
| **适配器** | 框架特有的事：TorchScript / TorchForce、JAX 预分配与编译缓存、C ABI `.so` 加载 | 每种框架写一个 |

两条沿用 openmm-ES 的原则（其 v0.3 §1 第 3 条、§6.1）：

- 进程之间只传明确的数值 schema 加版本号，不传 pickle、tensor 或 JAX 对象。
- 身份靠 `run_id` + `seq` + 单调递增的版本号，不用 hash。

## 3. 字段

### 3.1 v0.1 字段保留不变

`name`、`version`、`physics` 中的单位与力语义、`buffers`、`stages`、`variants`、`scheduling`、`side_effects`、`compatibility` 的含义都不变。

- 只有 `force_provider` + `native_c_abi` 的模块必须写 `buffers` / `stages` / `variants` / `scheduling` / `side_effects`：这些字段描述的是进程内 kernel 级调度。
- 其他适配器按 ARCH §4.3 视为 Opaque：可以接入，但不参与 kernel 级重排。缺 `side_effects` 时降为 opaque，不报错。
- `abi_version: "0.1"` 的 manifest 继续有效，按以下默认值解释：`timing.policy = same_step`、`process.model = in_process`、`adapter.type = native_c_abi`。
- v0.1 的 `physics.time_policy` 和 `physics.update_interval_steps` 并入 §3.3 的 `timing`；旧写法当别名接受。

### 3.2 `kind`：模块对动力学做什么

| 值 | 含义 | 会不会改变动力学 |
|---|---|---|
| `force_provider` | 输出能量和力，积分器在**同一步**使用 | 会，在每步的关键路径上 |
| `periodic_update` | 自己不算每步的力；产出参数或表格，在段边界提交给 OpenMM 里的 Force（如 TorchForce、CustomCVForce），力由 OpenMM 算 | 会，但只在段边界变 |
| `observer` | 读快照，产出记录（如 ΔG）；从不写回力或状态 | 不会 |

保留、v0.2 不定义：`orchestrator`（多 Context、轨迹池，对应 string / FFS / 多 walker，见 openmm-ES v0.3 §7.4）。

### 3.3 `timing`：什么时候算、结果什么时候生效

```yaml
timing:
  policy: same_step | segment_boundary | lagged
  # policy = segment_boundary 时必填
  segment_steps: 500        # runtime 用 integrator.step(segment_steps) 推进
  update_stride: 1          # 每第 k 个边界才更新
  mode: strict | async_lagged
  # policy = lagged 时必填
  interval_steps: 25000
  max_pending: 2            # 含正在算的
  on_backlog: error | skip
```

| policy | 语义 | 来源 |
|---|---|---|
| `same_step` | 同 v0.1：必须用本步坐标，不能用上一步的结果 | ARCH §1.1、§5 |
| `segment_boundary` | 参数只在两次 `step()` 之间提交；**边界 b 提交的版本管 (b, b+n]**。`strict`：更新边界等结果到了再提交。`async_lagged`：提交已收到的最新结果，记录 `produced_at_step` | openmm-ES physics_contract §3、§4（其中已实测：开 CUDA Graphs 时也没有一步延迟） |
| `lagged` | 结果迟到，按 `step` / `time_ps` 对齐，永不写回动力学。队列满默认报错；`skip` 必须显式选，且计数 | JAXPBSA ONLINE_SCHEDULING |

**种类与时序的允许组合：**

| kind | 允许的 policy |
|---|---|
| `force_provider` | `same_step` |
| `periodic_update` | `segment_boundary` |
| `observer` | `lagged`，或 `segment_boundary` + `strict`（相当于 JAXPBSA 的同步 reporter） |

**标注规则（落实 ARCH §1.1 "不能……而不标注"）：** 凡是不是 `same_step` 的模块，runtime 在它产出的每个结果文件头里写明 policy、mode、`segment_steps` / `interval_steps`；`async_lagged` 和 `lagged` 的每条记录带 `produced_at_step`。

### 3.4 `io`：非力模块的数据进出

```yaml
inputs:
  snapshot:
    fields: [positions]        # positions | velocities | box | cv_values | group_energies
    atoms: {indices_file: solute_idx.npy}   # 子集；缺省为全体系
    units: {length: angstrom}  # 模块要的单位；runtime 负责换算
    dtype: float64
outputs:
  parameters:                  # periodic_update
    global: [s0, k]            # Context.setParameter 的名字
    tables:                    # updateParametersInContext 的对象
      - {force: metad_cv, function: bias}
  records:                     # observer
    fields: {delta_g_mmpbsa: kcal/mol, margin_A: angstrom}
    sink: csv | jsonl          # runtime 写盘、每条 flush
```

- 读快照（`getState` 或 `getCollectiveVariableValues`）是同步点，频率由 `timing` 决定（openmm-ES v0.3 §5.5）。
- 单位由模块声明、runtime 换算一次。依据：JAXPBSA ONLINE_PLAN 把 nm→Å 列为最容易出错的地方，专门写了断言。

### 3.5 `process`：在哪个进程里跑

```yaml
process:
  model: in_process | sidecar
  entry: "jaxpbsa.online_worker:build"   # sidecar / python_callable 的入口
  env_before_start:                      # 在 worker 解释器启动前设置
    XLA_PYTHON_CLIENT_PREALLOCATE: "false"
  cpu_threads: 1
  restart: {on_crash: relaunch, max_relaunch: 3, replay_pending: true}
```

- sidecar 的消息层从 openmm-ES 的 `esc.v2` 提炼：信封（`run_id`、`walker_id`、`session`、`seq`、`step`）、ACK、`PREPARED → COMMITTED`、重放未确认消息。由 MOLINK 统一提供，openmm-ES 和 JAXPBSA 都改用它。
- 环境变量必须在 worker 解释器启动前设置，不能 fork 已有 CUDA Context（JAXPBSA 已踩过的坑）。

### 3.6 `resources`：GPU 怎么分

```yaml
resources:
  gpu:
    device: same_as_md
    critical_path: false          # force_provider 必须为 true
    memory: {framework_prealloc: false, max_fraction: null}
    mps: {thread_percentage: 30, priority: 1}   # 可选
```

runtime 的仲裁规则（建议）：

- 只要有框架和 OpenMM 共用一张卡，框架的显存预分配必须关掉。依据：JAXPBSA 文档记录 JAX 默认预占 75% 显存，会让 OpenMM Context 起不来。
- MPS 限额只给 `critical_path: false` 的模块，关键路径上的模块不限。
- 声明了 MPS，runtime 在预热前确认 daemon 可联系，失败就报错（照搬 JAXPBSA 现有行为）。
- 数值 30 / 1 只是例子，取自 JAXPBSA RESULTS §18.23（4090 上 5000 步间隔 overhead 11.8% → 3.9%）。runtime 不设默认值，换卡要重测。

### 3.7 `adapter`：框架只出现在这里

```yaml
adapter:
  type: native_c_abi | openmm_force | python_callable
  framework: none | torch | jax
  options: {}        # 框架特有选项；契约和 runtime 核心不读它，只交给对应适配器
```

| type | 模块提供什么 | runtime 怎么用 |
|---|---|---|
| `native_c_abi` | v0.1 的 `.so`（`abi.h`） | 同 v0.1 |
| `openmm_force` | 一个 builder，返回若干 OpenMM Force 对象，并列出可提交的全局参数名 / 表格名 | 加进 System；在段边界提交参数；力由 OpenMM 算（Opaque） |
| `python_callable` | 一个 Python 可调用对象：吃纯数组，吐纯数组或字典 | `observer` / `periodic_update`：放进 worker 调用；`force_provider`：挂在 OpenMM `PythonForce` 回调后面（openmmml 1.6 就是这么接 MACE 的，见 `env/locks.md`）。JAX MLP 走这条只是假设，没验证 |

### 3.8 `lifecycle`：checkpoint 与续跑

```yaml
lifecycle:
  checkpoint: joint | md_only | none     # joint：MD 等 worker 的 checkpoint 完成后才写自己的
  resume: replay_pending | fresh
```

- 续跑身份按字段名逐项比较（同 openmm-ES `identity.json` 的做法），不用 hash。
- 与现有代码冲突：`molink/cache.py` 的缓存键用 sha256。是否改由用户定（TODO T7）。

### 3.9 `startup`：启动与环境搬运

```yaml
startup:
  reuse: per_run | resident        # resident：一个作业只起一次进程，连续接任务
  stage_env: none | local_copy     # local_copy：作业开头把环境作为一个归档拷到节点本地再展开
```

- 依据：T0 实测，181 CPU 上 A2 冷启动 120.5 s、热启动 6.5 s，慢在冷读文件；用户确认集群上全是冷启动、大量 IO、有时反复启动。
- `resident` 省掉同一作业内的反复启动。
- `local_copy` 是否真比从 NFS 冷读快**没测过**；它要拷贝生产环境 `openmm_dev`，实施前要用户同意。

## 4. 例子

### 4.1 JAXPBSA online（observer + sidecar）

```yaml
abi_version: "0.2"
name: jaxpbsa_online
version: "0.1.0"
kind: observer
timing: {policy: lagged, interval_steps: 25000, max_pending: 2, on_backlog: error}
inputs:
  snapshot: {fields: [positions], atoms: {indices_file: solute_idx.npy},
             units: {length: angstrom}, dtype: float64}   # 线上坐标类型；模块内部精度另由模块配置定（见下注）
outputs:
  records:
    fields: {delta_g_mmpbsa: kcal/mol, delta_g_pb: kcal/mol, margin_A: angstrom,
             solver_iters: "1", converged: bool}
    sink: csv
process:
  model: sidecar
  entry: "jaxpbsa.online_worker:build"          # 现在叫 OnlineMMPBSA，入口需要从 JAXPBSA 里拆出
  env_before_start: {XLA_PYTHON_CLIENT_PREALLOCATE: "false"}
  cpu_threads: 1
resources:
  gpu: {device: same_as_md, critical_path: false,
        memory: {framework_prealloc: false}, mps: {thread_percentage: 30, priority: 1}}
adapter: {type: python_callable, framework: jax}
lifecycle: {checkpoint: none, resume: fresh}
startup: {reuse: resident, stage_env: none}
```

JAXPBSA 里因此可以删掉的胶水：worker 进程管理、MPS 检查、背压、CSV 落盘、跨进程计时。留下的只有分析器本身。

**更正（2026-11-15，用户对"要我把契约 §4.1 例子改成 `dtype: float64` 并加注释吗？"答"可以"）**：例子原写 `dtype: float32`，改为 `float64`。
`inputs.snapshot.dtype` 是 runtime 交给模块的坐标类型；原值把 JAXPBSA 的**内部计算精度**（默认 fp32 数组 + fp64 归约，`jaxpbsa/__init__.py:29-30`；
选 fp32 是为速度，JAXPBSA `CHANGELOG.md:203`、`RESULTS.md:46-54`）写成了线上类型。核对依据：JAXPBSA 原版线上就是 float64
（`online_async.py:313`、`online.py:310`）；OpenMM 8.5.2 CUDA 实测 `getPositions(asNumpy=True)` 在 single / mixed / double 下都返回 float64，
mixed / double 保留双精度，single 只有 float32 分辨率（2026-11-15，181）。模块内部精度放在模块配置里（PoC 的 `precision` 字段，见
`docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md` §9 B7）。

### 4.2 openmm-ES 路径 A（periodic_update，进程内）

```yaml
abi_version: "0.2"
name: es_umbrella
version: "0.1.0"
kind: periodic_update
timing: {policy: segment_boundary, segment_steps: 500, update_stride: 1, mode: strict}
inputs:
  snapshot: {fields: [positions], dtype: float64}    # 段边界读 CV 用
outputs:
  parameters: {global: [s0, k]}
process: {model: in_process}
adapter:
  type: openmm_force
  framework: torch
  options: {builder: "om_sampling.runtime.openmm_torchforce:build_path_a",
            useCUDAGraphs: true}
lifecycle: {checkpoint: md_only, resume: fresh}
```

### 4.3 openmm-ES 路径 B MetaD（periodic_update + sidecar）

与 4.2 的差别：`process.model: sidecar`、`timing.mode: strict | async_lagged`、`outputs.parameters.tables: [{force: metad_cv, function: bias}]`、`lifecycle: {checkpoint: joint, resume: replay_pending}`。**多 walker 写不进 v0.2**（要 `orchestrator`，见 §6）。

### 4.4 JAX MLP（未来，假设形态）

> **注（2026-10-29）：** 本例假设的 `python_callable` + `PythonForce` 路径已被实测动摇：openmm_kokkos 在 2080 Ti 上测得 PythonForce（JAX）每步额外 3.1–5.2 ms，且工作线程路径偶发 NaN（`/home/ruigengji/openmm_kokkos/results/P1-4/CONCLUSIONS.md` §5）。替代形态（编译后进程内执行，如 openmm-jax 的 `JaxForce` / PJRT）列在 `docs/MERGE_KOKKOS_PLAN.md` §4，按计划在 M5 改契约，届时给用户看。下面的 YAML 暂不改。

```yaml
abi_version: "0.2"
name: jax_mlp
version: "0.0.0"
kind: force_provider
timing: {policy: same_step}
physics: {result: [energy, forces], force_semantics: conservative_gradient,
          energy_units: kJ/mol, force_units: kJ/mol/nm, position_units: nm}
process: {model: in_process}
resources: {gpu: {device: same_as_md, critical_path: true, memory: {framework_prealloc: false}}}
adapter: {type: python_callable, framework: jax, options: {entry: "…"}}
startup: {reuse: resident}
```

和 JAXPBSA 一起跑时，两个 JAX 模块加 OpenMM 共用一张卡：runtime 按 §3.6 关掉两边的预分配，MPS 限额只给 JAXPBSA。

## 5. runtime 按种类要做的事

| 职责 | force_provider | periodic_update | observer |
|---|---|---|---|
| 驱动 `step(n)` 段循环 | — | ✓ | segment_boundary 时 ✓ |
| 段边界读快照、换算单位 | — | ✓ | ✓ |
| 版本号分配、提交（setParameter / updateParametersInContext）、记录 | — | ✓ | — |
| 排队、背压、迟到对齐 | — | async_lagged 时 ✓ | ✓ |
| 结果文件头标注 policy / lag | — | ✓ | ✓ |
| 启动 worker、设环境变量、MPS 检查 | python_callable 时 ✓ | sidecar 时 ✓ | sidecar 时 ✓ |
| GPU 显存与 MPS 仲裁 | ✓ | ✓ | ✓ |
| joint checkpoint、重放 | — | ✓ | — |
| 常驻进程、环境搬运 | ✓ | ✓ | ✓ |

## 6. v0.2 不做

- `orchestrator`：多 Context、多 walker、string / FFS。openmm-ES 的多 walker 现有实现照旧在它自己里面跑。
- 跨节点 `tcp://`（openmm-ES 用户 2026-10-16 已决定暂不做）。
- CUDA IPC 数据面（openmm-ES v0.3 §6.2：不是 V1 前提）。
- 运行中热替换 TorchScript 模型：TorchForce 做不到，只能重建 Context（openmm-ES v0.3 §5.1）。
- native lowering、D / E 消融相关的调度扩展。
- 新的数值门槛或判据：本草案没有新增任何阈值；出现的数字都标了出处。

## 7. 校验器要改的地方

> **2026-11-18 已实施（R4，`molink/manifest.py`）**，`schemas/module-manifest.schema.json` 一行未做。下表是实施前的原文。

| 位置 | 现在 | 改成 |
|---|---|---|
| `molink/manifest.py:14` `SUPPORTED_ABI` | `{"0.1"}` | `{"0.1", "0.2"}` |
| `molink/manifest.py:16` `REQUIRED_TOP` | 10 个键全必填 | 按 kind + adapter 分组必填（§3.1） |
| `molink/manifest.py:31` `KNOWN_KINDS` | `{"force_provider"}` | 三种 kind（§3.2） |
| `molink/manifest.py:184`–`:189` | 非 `same_step` 一律报错 | 按 §3.3 的组合表校验；未知 policy、缺必填字段仍然报错（保留 F4 修复的精神：未知时间语义不能静默接受） |
| `schemas/module-manifest.schema.json` | v0.1 | 同步加 §3.2–§3.9 |

## 8. 待用户决定

1. 缓存与续跑身份：`cache.py` 的 sha256 是否改成版本号（TODO T7）。
2. `stage_env: local_copy` 要拷贝生产环境 `openmm_dev`，做不做、拷到哪。
3. ~~openmm-ES 的 `esc.v2` 消息层是否整体搬进 MOLINK，由 MOLINK 统一提供（§3.5）。~~ **已定（用户 2026-11-11）："从 openmm-ES 提取通用部分 才是我们 这个基坐吧。。。"**：搬进 MOLINK，见 `docs/RUNTIME_DESIGN.md`。
