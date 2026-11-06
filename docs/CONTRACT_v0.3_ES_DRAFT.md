# 契约补洞草案：openmm-ES 接入（F1，2026-11-02）

> **状态：Claude 起草（2026-11-02），等用户审。用户说"加"之前不并入契约、不改校验器和代码、不改 openmm-ES。**
> 依据是 `docs/OPENMM_ES_REQUIREMENTS.md`（E1–E14、§2.2 OpenMM 耦合）。本草案在 v0.2（`docs/CONTRACT_v0.2.md`）上**加**字段；设备层字段在另一份草案 `docs/CONTRACT_v0.3_DRAFT.md`（用户 2026-11-02 "可以"，后排）。两份将来合成 v0.3。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `docs/OPENMM_ES_REQUIREMENTS.md` | 本草案每个字段对应的需求编号与出处 |
| `docs/CONTRACT_v0.2.md` | 被补的契约；本草案不改它已有字段的含义 |
| `docs/CONTRACT_v0.3_DRAFT.md` §2.4 | `physics.coordinates`，与 §2.4 的"看到的坐标"相关 |
| `openmm-ES/docs/physics_contract.md` §3–§6、`openmm-ES/docs/protocol.md` | 下文字段的语义直接沿用这两份 |

## 0. 用户原话

- 2026-11-02："你先把 它的 需求 搞明白了 然后我们准备 接入打地基"
- 2026-11-02（对"要我做 F1 吗？"）："搞起来 （ 以及 你少一个东西叫做emm 和 整个openmm 的耦合"

## 1. 做法

1. 按需求表补字段（§2），每个字段注明对应的 E 编号和 openmm-ES 出处。
2. 用 v0.2 + 本草案字段，把 openmm-ES 的四种用法各写一份 manifest（§3）。
3. 写不出来的地方逐条列出（§4）——这就是还缺的东西。

## 2. 补的字段

### 2.1 `timing`（`policy: segment_boundary` 时）

```yaml
timing:
  policy: segment_boundary
  segment_steps: 500
  update_stride: 1
  modes: [strict, async_lagged]   # 模块支持哪些；用哪个是运行配置（v0.2 的单值 mode 改为"支持列表"）
  commit_lag_steps: 1             # 新：0 = 在 b 提交（路径 A）；1 = 在 b 读、b+1 提交（D1：MetaD / OPES / eABF）
  backpressure:                   # 新：只对 async 有意义
    at: checkpoint
    max_lag_checkpoints: 1        # D4 默认 K = 1；strict 与多 walker 恒为 0
```

| 字段 | 语义 | E / 出处 |
|---|---|---|
| `commit_lag_steps` | 边界 b 采样，在 b + lag 提交，该版本管 (b+lag, b+lag+n]。lag = 1 时 runtime 必须在 b 后先 `step(1)` 再提交，最后一个边界的提交跨 `run()` 挂起并写进 checkpoint | E2；contract §5 |
| `modes` | v0.2 把 `mode` 写成模块字段；openmm-ES 里 strict / async 是每次运行选的，模块只决定支持哪些（string 只支持 strict） | E6；protocol §6 |
| `backpressure` | 什么都不丢；MD 在自己的 checkpoint 处等，最多领先 Sidecar K 个 checkpoint | E8；protocol §5 |

### 2.2 `inputs.snapshot`：读数怎么算、附带什么

```yaml
inputs:
  snapshot:
    fields: [positions, box]
    readout:
      source: module_recompute      # 新：module_recompute（模块自己的 CV 图在下面的精度上重算）| platform（如 getCollectiveVariableValues）
      precision: float64
    extras:                         # 新：随样本一起交给 Sidecar 的量
      metric: {kind: mass_weighted_jacobian}   # string：d×d metric
      aux: [lambda]                             # eABF：扩展变量
```

理由：openmm-ES 明确不用平台精度的 `getCollectiveVariableValues` 当读数，否则 hill 中心与后续历史都会变（E4；perf repair §5 R3）。

### 2.3 `outputs.parameters`：参数名由配置生成、表的出界行为、每个 walker 各自的目标

```yaml
outputs:
  parameters:
    global: from_config           # 新：允许"由运行配置生成"（路径 A 的名字是 <bias>_<kappa|at>_<cv>）
    tables:
      - name: from_config         # 表名同理（metad_<bias> / opes_<bias> / eabf_<bias>）
        dims: from_config         # 1–3 维，网格由配置给
        outside: stop_run         # 新：stop_run（MetaD / OPES，N1）| clamp_and_continue（eABF 的 λ，A5）
    per_walker: false             # 新：true = 每个 walker 拿自己的目标（string）
```

E5；contract §5 N1、§5.2 A5；protocol §6 `string`。

### 2.4 新的顶层块 `openmm`：与 OpenMM 的耦合（`OPENMM_ES_REQUIREMENTS.md` §2.2）

```yaml
openmm:
  context_owner: runtime          # runtime | module —— 谁建 Context、驱动积分（默认值待用户定，见 §6）
  system_edits:                   # 建 Context 之前对 System 的修改；runtime 按声明顺序执行并记进身份
    adds_forces: [TorchForce, CustomCVForce]
    adds_particles: 0             # eABF：2
    edits_existing: []            # eABF：[{force: NonbondedForce, action: append_zero_particles}]
    incompatible_with: []         # eABF：[CustomNonbondedForce, GBSAOBCForce, CustomGBForce, AmoebaGeneralizedKirkwoodForce, HippoNonbondedForce]
    defines_molecules: false      # eABF：true（k=0 键把两个虚拟粒子连成一个分子，影响平移与 barostat）
  integrator:
    requires: force_at_step_start # D1 依赖它；CustomIntegrator 时 runtime 警告
  platform_properties:
    Precision: from_run
    DeterministicForces: required_for_bitwise_resume   # 不设也能跑，但不再承诺逐位续跑
  positions_seen: wrapped_per_molecule   # 模块收到按分子平移过的坐标，跨分子量自己做最小镜像
  restart_channel: checkpoint_only       # 续跑只走 createCheckpoint / loadCheckpoint，不用 setPositions
  state_outside_checkpoint: [active_tables, pending_commit, version_records]   # runtime 必须与 OpenMM checkpoint 一起存
```

| 字段 | 为什么要写进契约 | 出处 |
|---|---|---|
| `context_owner` | openmm-ES 现在自己建 Context（`api.py:324`）；MOLINK 要接管还是只描述，是接入方式的根本分叉 | §2.2 (a) |
| `system_edits` | eABF 加粒子、改 NonbondedForce、靠键定义分子；不声明，runtime 无法检查与别的模块冲突（例如两个模块都往 System 加粒子，或别的模块加了 CustomNonbondedForce） | §2.2 (b)；`openmm_torchforce.py:322`–`:415` |
| `integrator.requires` | lag-1 时序依赖"一步开头算力" | contract §5 "Integrators" |
| `platform_properties` | 逐位续跑依赖 DeterministicForces；`api.Job` 现在只传 Precision（事实，见需求文档 §2.2 (a)） | `api.py:322`；contract §3 |
| `positions_seen` | 与 `CONTRACT_v0.3_DRAFT.md` §2.4 的 `physics.coordinates` 是同一类问题：TorchForce 收到的是平移后的坐标，openmm-ES 的 CV 自己做最小镜像 | Plan §14；contract §1 |
| `restart_channel`、`state_outside_checkpoint` | OpenMM checkpoint 不含表、挂起的提交、版本记录 | contract §3、§5 "Restart" |

### 2.5 `process`（`model: sidecar` 时）

```yaml
process:
  model: sidecar
  protocol: esc.v2                # 新：消息层；是否由 MOLINK 统一提供仍待用户定（v0.2 §8 第 3 条）
  work_dir: shm_mirrored          # 新：/dev/shm 工作目录 + 后台镜像回输出目录（E12）
  restart: {on_crash: relaunch, max_relaunch: 3, replay_pending: true}   # v0.2 已有
```

### 2.6 多 walker（**v0.2 明确不做；这里只是写出来给用户看，是否进契约待定**）

```yaml
walkers:
  count: from_run
  shared_sidecar: true            # D2
  strict_rounds: true             # strict = PLUMED WALKERS_MPI 轮次（barrier）
  checkpoint: consistent_cut      # 所有 walker 同步写 checkpoint，从共同 checkpoint 续跑
  supported_methods: [metad, string]
```

E11；contract §6；protocol §7。

## 3. 四种用法写成 manifest

### 3.1 路径 A：umbrella / 随时间调参（不带 Sidecar）

```yaml
abi_version: "0.3"
name: es_path_a
version: "0.1.0"
kind: periodic_update
timing: {policy: segment_boundary, segment_steps: from_run, update_stride: 1, modes: [strict], commit_lag_steps: 0}
inputs:
  snapshot: {fields: [positions, box], readout: {source: module_recompute, precision: float64}}
outputs:
  parameters: {global: from_config}
process: {model: in_process}
adapter: {type: openmm_force, framework: torch,
          options: {builder: "om_sampling.runtime.openmm_torchforce:PathABias"}}
openmm:
  context_owner: runtime
  system_edits: {adds_forces: [TorchForce], adds_particles: 0, defines_molecules: false}
  integrator: {requires: none}
  platform_properties: {Precision: from_run, DeterministicForces: required_for_bitwise_resume}
  positions_seen: wrapped_per_molecule
  restart_channel: checkpoint_only
  state_outside_checkpoint: [version_records]
lifecycle: {checkpoint: md_only, resume: fresh, identity: by_fields}
```

### 3.2 路径 B：WT-MetaD（Sidecar）

```yaml
abi_version: "0.3"
name: es_metad
version: "0.1.0"
kind: periodic_update
timing: {policy: segment_boundary, segment_steps: from_run, update_stride: from_run,
         modes: [strict, async_lagged], commit_lag_steps: 1,
         backpressure: {at: checkpoint, max_lag_checkpoints: 1}}
inputs:
  snapshot: {fields: [positions, box], readout: {source: module_recompute, precision: float64}}
outputs:
  parameters: {tables: [{name: from_config, dims: from_config, outside: stop_run}], per_walker: false}
process: {model: sidecar, protocol: esc.v2, work_dir: shm_mirrored,
          entry: "om_sampling.sidecar.worker", restart: {on_crash: relaunch, max_relaunch: 3, replay_pending: true}}
adapter: {type: openmm_force, framework: torch,
          options: {builder: "om_sampling.runtime.openmm_torchforce:PathBMetaD", sidecar_method: metad}}
openmm:
  context_owner: runtime
  system_edits: {adds_forces: [CustomCVForce, TorchForce], adds_particles: 0, defines_molecules: false}
  integrator: {requires: force_at_step_start}
  platform_properties: {Precision: from_run, DeterministicForces: required_for_bitwise_resume}
  positions_seen: wrapped_per_molecule
  restart_channel: checkpoint_only
  state_outside_checkpoint: [active_tables, pending_commit, version_records]
lifecycle: {checkpoint: joint, resume: replay_pending, identity: by_fields}
walkers: {count: from_run, shared_sidecar: true, strict_rounds: true, checkpoint: consistent_cut}
```

OPES 与此相同，只差 `sidecar_method: opes`、不支持多 walker（P2）。

### 3.3 子采样 eABF（Sidecar，往 System 加粒子）

```yaml
abi_version: "0.3"
name: es_eabf
version: "0.1.0"
kind: periodic_update
timing: {policy: segment_boundary, segment_steps: from_run, update_stride: from_run,
         modes: [strict, async_lagged], commit_lag_steps: 1,
         backpressure: {at: checkpoint, max_lag_checkpoints: 1}}
inputs:
  snapshot: {fields: [positions, box], readout: {source: module_recompute, precision: float64},
             extras: {aux: [lambda]}}
outputs:
  parameters: {tables: [{name: from_config, dims: 1, outside: clamp_and_continue}]}
process: {model: sidecar, protocol: esc.v2, work_dir: shm_mirrored, entry: "om_sampling.sidecar.worker"}
adapter: {type: openmm_force, framework: torch,
          options: {builder: "om_sampling.runtime.openmm_torchforce:PathBEABF", sidecar_method: eabf}}
openmm:
  context_owner: runtime
  system_edits:
    adds_forces: [HarmonicBondForce, CustomCompoundBondForce, CustomCVForce, TorchForce]   # 非周期另加 tether
    adds_particles: 2
    edits_existing: [{force: NonbondedForce, action: append_zero_particles}]
    incompatible_with: [CustomNonbondedForce, GBSAOBCForce, CustomGBForce, AmoebaGeneralizedKirkwoodForce, HippoNonbondedForce]
    defines_molecules: true
  integrator: {requires: force_at_step_start}
  platform_properties: {Precision: from_run, DeterministicForces: required_for_bitwise_resume}
  positions_seen: wrapped_per_molecule
  restart_channel: checkpoint_only
  state_outside_checkpoint: [active_tables, pending_commit, version_records]
lifecycle: {checkpoint: joint, resume: replay_pending, identity: by_fields}
```

### 3.4 restrained string（多 walker，只 strict）

```yaml
abi_version: "0.3"
name: es_string
version: "0.1.0"
kind: periodic_update
timing: {policy: segment_boundary, segment_steps: from_run, update_stride: from_run,
         modes: [strict], commit_lag_steps: 0}
inputs:
  snapshot: {fields: [positions, box], readout: {source: module_recompute, precision: float64},
             extras: {metric: {kind: mass_weighted_jacobian}}}
outputs:
  parameters: {global: from_config, per_walker: true}
process: {model: sidecar, protocol: esc.v2, work_dir: shm_mirrored, entry: "om_sampling.sidecar.worker"}
adapter: {type: openmm_force, framework: torch,
          options: {builder: "om_sampling.runtime.openmm_torchforce:PathABias", sidecar_method: string}}
openmm:
  context_owner: runtime
  system_edits: {adds_forces: [TorchForce], adds_particles: 0, defines_molecules: false}
  integrator: {requires: none}
  platform_properties: {Precision: from_run, DeterministicForces: required_for_bitwise_resume}
  positions_seen: wrapped_per_molecule
  restart_channel: checkpoint_only
  state_outside_checkpoint: [version_records]
lifecycle: {checkpoint: joint, resume: replay_pending, identity: by_fields}
walkers: {count: from_run, shared_sidecar: true, strict_rounds: true, checkpoint: consistent_cut}
```

## 4. 还写不出来的（缺口）

| # | 缺口 | 在哪个用法里暴露 | 为什么现有字段不够 |
|---|---|---|---|
| G1 | **"模块"与"作业配置"没分开** | 全部 | openmm-ES 的 CV、bias、网格、参数名都来自每次作业的 YAML（`cvs` / `biases`），manifest 里只能写 `from_config`。契约现在描述的是"模块固定做什么"（Tool S 那种），表达不了"同一个模块，配置决定它做什么"。需要定：manifest = 方法能力声明，作业配置 = 另一份 schema，两者怎么组合、身份怎么算 |
| G2 | **一个作业里几个构造器共享状态** | 路径 B、eABF、string | `PathBMetaD(pa, spec, system)` 吃 `PathABias` 的实例（共用 CVSet 和读数图）；路径 A 与路径 B 在同一 System 里同时存在。契约里每个模块各自有 builder，表达不了"模块 B 的 builder 需要模块 A 的产物" |
| G3 | **读数的产出者是谁** | 全部 | 读数（float64 重算、metric、aux）由 `PathABias` / `PathBEABF` 的方法算（`cv_values_from_state`、`metric_from_state`、`aux_from_state`）。`readout.source: module_recompute` 写了"模块自己算"，但没写 runtime 用什么接口调它 |
| G4 | **方法层的约束** | MetaD、OPES | `pace = segment_steps × update_stride`、周期 CV 网格必须 [−π, π]、周期与非周期不能混在一张表、OPES 只能单 walker：这些是方法自己的校验，契约不需要逐条复制，但需要一个"由模块在 build 时自查、失败即拒绝"的约定 |
| G5 | **多 walker 的整体语义** | MetaD 多 walker、string | §2.6 写得出形态，但 v0.2 明确不做 orchestrator；async 多 walker 不可逐位复现、walker 崩溃整体停这些语义没有落点 |
| G6 | **Sidecar 的入口参数** | 全部 Sidecar 用法 | `entry` 只写了模块路径；openmm-ES 的 Sidecar 由 `sidecar/process.py` 用 Popen 带一串参数启动（端点、配置文件、工作目录、`--parent-pid`），契约没有"启动参数由谁给"的约定 |
| G7 | **身份字段的来源** | 全部 | `identity: by_fields` 写了原则；openmm-ES 的身份字段（每 CV 的解析后原子、参考数组、网格、mode、平台精度）大部分来自作业配置（又回到 G1） |

**结论（事实层面）**：时序、读数、出界、背压、OpenMM 耦合这些"运行时形态"，加上 §2 的字段之后四种用法都写得出来；写不出来的集中在 G1–G3：openmm-ES 是"配置驱动的一体化作业"，而契约假设的是"自描述的独立模块"。

## 5. 实施时要改的地方（现在不改）

| 位置 | 改什么 |
|---|---|
| `molink/manifest.py`、schema | 先补 v0.2 校验（至今未做），再加本草案字段；`from_config` 作为合法值 |
| `docs/CONTRACT_v0.2.md` §4.2 | builder 写错（`build_path_a` 不存在），改为实际构造器 |
| ARCH §5.2 | 并入时加一段指向 v0.3 |

## 6. 待用户决定

1. 本草案 §2.1–§2.5 的字段是否加进契约（说"加"）。
2. `openmm.context_owner` 的方向：**MOLINK runtime 拥有 Context**（openmm-ES 的 `api.Job` 退化为适配器，段循环 / Sidecar / checkpoint 由 MOLINK 驱动），还是 **openmm-ES 继续拥有**（MOLINK 只描述、校验、调度它）。
3. G1 怎么解：manifest 与作业配置分两份 schema，还是 manifest 允许内嵌配置。
4. 多 walker（§2.6）是否进契约。
5. esc.v2 是否由 MOLINK 统一提供（v0.2 §8 第 3 条，原样保留）。

## 未确认（Claude 推断）

- G1–G3 可能说明"模块 = 一个 Force 的提供者"这个抽象对 openmm-ES 太细：它的自然粒度是"一个采样方法 + 它的 CV 集"。如果 §6 第 2 条选"MOLINK 拥有 Context"，MOLINK runtime 大概要吃一份作业配置、调用 openmm-ES 的构造器，并接管 `SegmentRunner` / `SidecarRunner` 现在做的事——工作量与风险都集中在这里（openmm-ES 的逐位续跑测试是验收标准）。
- 如果选"openmm-ES 继续拥有"，MOLINK 能做的主要是：校验 manifest、统一启动与环境（`startup`、`resources`）、把 esc.v2 提成通用库给 JAXPBSA 用；openmm-ES 代码几乎不动。
- 两条路的工作量和收益都没估算过；选哪条是用户的决定。
