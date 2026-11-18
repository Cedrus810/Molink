# molink/runtime 提取出处账(提取不重写,RUNTIME_DESIGN.md §3/§7)

来源仓库:`/home/ruigengji/openmm-ES`(另一窗口活跃开发中,提取按快照进行,上游漂移留给 R5 切换时对账)。
原则:逻辑逐字不动;只改包内导入与两处已注明的适配点;文件与协议格式一字不改(RUNTIME_DESIGN §7.1)。

## R1 快照(2026-11-18 05:38 JST)

| MOLINK 落位 | openmm-ES 源文件 | 源 sha256(快照时) | 适配 |
|---|---|---|---|
| `molink/runtime/transport/__init__.py` | `src/om_sampling/transport/__init__.py` | `8c73d84505b3dab65b311b9e525bd1ef876f98115cc2051fa63c847d549ee945` | 无 |
| `molink/runtime/transport/protocol.py` | `src/om_sampling/transport/protocol.py` | `9a839531e61188c6741dcb8c344cc314a6565415aa20d94c255d6fe2d13ef8cc` | 无 |
| `molink/runtime/transport/zmq.py` | `src/om_sampling/transport/zmq.py` | `9a823c4a30575b22b917fc04d6b8b3f46a44cb36f6a3108c8fd060c20c3a6d19` | 无 |
| `molink/runtime/client.py` | `src/om_sampling/runtime/sidecar_client.py` | `890ec6b721d2a00bcda774eca8b9186007baf7a4d4cf87f228e48ea2c1c2e590` | `..transport` → `.transport`(2 行导入) |
| `molink/runtime/state_store.py` | `src/om_sampling/sidecar/state_store.py` | `6aa4329becace598cfa23ec062733da9ed77fe49c436f29a2f9935fe5f1420d2` | 无 |
| `molink/runtime/process.py` | `src/om_sampling/sidecar/process.py` | `3b68a9faa03b722774d6d1f0283671728172cd9c77aa0e155bc72efb7e728549` | 见下"适配点" |

`SRC` 常量(`process.py`)语义不变:`dirname(__file__)/../..` 在 openmm-ES 指向其 `src/`,在 MOLINK 指向仓库根,
worker 子进程靠它把包根放进 PYTHONPATH。

## 适配点(逐条,均为行为保持)

1. **client.py 导入改写**:`from ..transport import …` → `from .transport import …`(包层级变化,仅此)。
2. **process.py 的 `dump_config`**:`om_sampling.spec.config.dump_config` 依赖 CV/bias spec(RUNTIME_DESIGN §7.2
   明确不搬)。本地 `_dump_config` 保持同一 YAML 输出(`yaml.safe_dump(…, sort_keys=False)`),接受任何带
   `to_dict()` 的 config(如 openmm-ES 的 `Config`)或普通 dict;CV/bias 的解析留给方法侧。
3. **process.py 的 worker 模块名**:`python -m om_sampling.sidecar.worker` 写死了 openmm-ES 的 worker;改为构造
   参数 `worker_module`,默认 `molink.runtime.worker`(R2 落位后即为目标值)。openmm-ES 在自己的过渡期可传
   `om_sampling.sidecar.worker`。

## R2 快照(2026-11-18,快照副本在提取时存于 /tmp/molink_r2_snapshot;行号以快照为准)

| MOLINK 落位 | openmm-ES 源 | 源 sha256(快照时) | 适配 |
|---|---|---|---|
| `molink/runtime/trajectory.py` | `src/om_sampling/runtime/trajectory.py` | `175928ce487b437914ac56de423035a93ca15b4784c1bc9101791e6fef48db64` | 无(逐字) |
| `molink/runtime/segment.py` | `openmm_torchforce.py` 的 `_trajectory_spec`/`_now`/`_named_diffs`/`SegmentRunner`(:662–1134) | `16e9e0b8f7608241d50c1f20e44f8763437dd0e69c62bd2e99c4ea41465f39f9`(整文件) | 见下"方法剥离" |
| `molink/runtime/sidecar_runner.py` | `openmm_torchforce.py` 的 `SidecarRunner`(:1135–1524) | 同上 | 见下"方法剥离" |
| `molink/runtime/worker.py` | `src/om_sampling/sidecar/worker.py` | `cc7d37684e44fd650e58913885a9e632c2811398c64dbe0d8988bae3fec2f6d3` | 见下"方法剥离" |
| `molink/runtime/multi.py` | `src/om_sampling/sidecar/multi.py` | `0362933048cb131d8613e5b8e5850071a5236b0dee57d0fd5c6dd4a9669000a0` | 同 worker 的四处 |
| `molink/runtime/multiwalker.py` | `src/om_sampling/runtime/multiwalker.py` | `ebb654a72b21b6506dffd4e1b3cacd66ece125fd000da417549f53f151c71649` | `..sidecar.process` → `.process`(1 行) |
| `molink/runtime/statistics.py` | `src/om_sampling/sidecar/methods/statistics.py` | `27d755adb3f01ff45149dc665dc95c69a57b56c0fb401b17f38314910b04ec93` | 无(逐字;SampleStatistics 是通用分析件) |
| `molink/runtime/interfaces.py` | RUNTIME_DESIGN §7.3/§7.4 的 R0 接口定稿(Readout/CommitTarget/Identity/LocalSchedule/MethodSpec/MethodError) | — | 新文件,只抄定稿接口,不新增抽象 |
| `molink/runtime/reference_methods.py` | `methods/schedule.py`(`c2191…`、`661373…` 为 probe/schedule 快照)、`methods/probe.py` 的移植 + 测试用 RoundProbeMethod | schedule `661373b50133498aaddeff9b7a93583c1cda1257751e6424b30eb983872e5f1f` / probe `c2191b311705cf4d53699dcf82c882240bfe6e70f5812b94550642ded3ebd4fb` | 方法留在 openmm-ES;这两个参考/测试方法按 worker 的新配置面移植,另有 round_probe(多 walker 测试的轮次参照,替代 MetaD 数学) |

## 方法剥离对照(R2 的全部行为性改动,均来自 §3 表与 §7.3/§7.4 定稿)

| openmm-ES 写死点 | molink/runtime 里 |
|---|---|
| runner 吃 `bias: PathABias`(`cv_values_from_state`/`cv_names`/`units`) | `Readout` 接口(values_from_state / cv_names / cv_units,可选 aux_names + aux_from_state / metric_from_state) |
| runner 吃 `bias.parameters / set_parameters`、`metad.values / set_values` | `CommitTarget` 接口(parameters / set_parameters / tables / set_table) |
| `_cv_identity` / `_bias_identity`(CV/bias spec 知识) | `Identity.identity_sections()`(使用者提供 cvs/biases 节);runner 照旧加 run/platform |
| `bias.scheduled_values(step)`(路径 A 本地日程) | 可选 `LocalSchedule.values(step)`;SidecarRunner 有 LocalSchedule 即拒绝(一个目标来源) |
| `self.metad`、`lag = 1 if metad`、string 强制 strict、`pace == n*stride` 检查、`check_inside`、版本日志表摘要 | `MethodSpec`(name / lag / modes / update_stride_rule / boundary_check / version_summary);`mode not in spec.modes` 拒绝语义与原 string 特判一致 |
| worker 引用 `CVOutsideGridError` | `MethodError` 基类(`code` 属性决定 esc.v2 ERROR code;CV_OUTSIDE_GRID 由方法自带的异常携带) |
| worker/multi 特判 `hills`/`log_name`/`new_records` | 通用附加日志钩子:方法声明 `log_names`,worker 经 `new_log_records()` 排空;文件名与记录内容不变(MetaD 的 5 元组归一化移入方法自身) |
| worker `load_config`(CV/bias spec 解析) | worker 配置为通用 YAML dict(通用键 `cv_names` / `cv_periods` / `biases` + `sidecar:` 选项);方法构造走 `sidecar.method_factory: "module:attr"` 入口点 |
| `_extra_state` 的 `tables = {metad.name: metad.values}`、`_resume` 的表恢复 | `CommitTarget.tables` / `set_table` 通用化(state.json 的键与内容不变) |
| CV_SAMPLE 的 `aux` 块键名 `"lambda"`(eABF) | 原样保留(一字不改;aux 目前唯一使用者是 eABF 的 λ,EXTRACTION 记录在案) |

环境变量与目录布局全部保留原名(`OM_ES_LAUNCHER_PID`、`OM_ES_TIMING`、`/dev/shm/om_es-<user>/…`、
`ipc://@om_es/…`),避免任何外部可见差异。

## 不搬(RUNTIME_DESIGN §7.2)

- `sidecar/methods/*`(MetaD / OPES / eABF / string / schedule / probe):方法,留在 openmm-ES;测试用的
  schedule / probe 与统计口径由 `molink/tests/runtime/` 以测试夹具形式移植。
- `PathABias` / `PathBMetaD` / `PathBEABF` / `PathAMolink` 等力的构造、`runtime/molink_force.py`、
  `backends/molink/`:力路径层,属 openmm-ES / KERNELCRAFT 接入范围。
- CV / bias 的 spec(`spec/cv.py`、`spec/bias.py`、`spec/config.py`)与读数图。
- `runtime/api.py`(openmm-ES 的一体化作业入口,`context_owner` 未决,见 CONTRACT_v0.3_ES_DRAFT §2.4)。

## 方法侧对接(给 openmm-ES 窗口,R2 完成后生效)

worker 骨架的方法面(§7.4,方法接口 on_sample/prepare/on_commit/state/load 本身不变):

- worker 不再 import `CVOutsideGridError`:方法自带异常继承 `molink.runtime.worker.MethodError`……
  (实际定义在 `molink.runtime.interfaces.MethodError`;`code` 属性决定 esc.v2 ERROR code,
  `CVOutsideGridError` 设 `code = "CV_OUTSIDE_GRID"` 即保持 MD 停跑语义。)
- `hills` / `log_name` 特判改为通用附加日志钩子:方法声明 `log_names`(额外 jsonl 日志名元组)并在采样后经
  `new_log_records()` 交出 `{日志名: [记录]}`;`hills.jsonl` 等文件名与记录内容不变(MetaD 的
  `[step, time, centre, height, walker]` → dict 归一化移入 MetaD 方法自身)。
- 方法构造走配置入口点:`sidecar.method_factory: "module:attr"`(openmm-ES 即
  `om_sampling.sidecar.methods:make_method`);worker 配置为通用 YAML dict,通用键 `cv_names` / `cv_periods` /
  `biases`(归一化 dict 列表)由配置生产方写入,其余键原样保留给方法工厂。

## 给 openmm-ES 窗口的交接(R1/R2 的最终验收与 R5,RUNTIME_DESIGN §4/§7.6)

2026-11-18 起这些模块在 MOLINK 里可用(提取不重写,出处账见上文;本窗口未改 openmm-ES 仓的任何文件):

```
molink/runtime/transport/{protocol,zmq}.py   esc.v2 消息 schema + ROUTER/DEALER
molink/runtime/client.py                     SidecarClient(序号/pending/重放/丢包检测/重启)
molink/runtime/process.py                    SidecarProcess(worker 子进程;worker_module 可传
                                             "om_sampling.sidecar.worker" 过渡)
molink/runtime/state_store.py                日志存储/镜像/截断/incarnation
molink/runtime/{trajectory,statistics}.py    DCD 帧 / 样本统计(逐字)
molink/runtime/{segment,sidecar_runner}.py   段循环 / SidecarRunner(R0 接口 + MethodSpec)
molink/runtime/{worker,multi,multiwalker}.py worker 骨架(工厂注入 + 通用日志钩子)
molink/runtime/interfaces.py                 Readout / CommitTarget / Identity / LocalSchedule / MethodSpec
molink/runtime/reference_methods.py          schedule/probe 移植 + round_probe(测试参照)
```

对方要做的(按 §7.6,由对方选择留转发层还是直接改 import):

1. **R1 验收**:`transport/`、`sidecar_client.py`、`process.py`、`state_store.py` 改为从 `molink.runtime`
   导入,跑你们现有的相关测试(protocol/restart/sidecar 全套);一次 strict 带 sidecar 的短跑 + 崩溃重放,
   与切换前输出逐字相同(除时间戳)。
2. **R2 验收**:同上,加 `segment.py` / `sidecar_runner.py` / `worker.py` / `multi.py` / `multiwalker.py` /
   `trajectory.py`。你们的 `SegmentRunner`/`SidecarRunner` 调用点要按 §7.3 换成接口注入(bias →
   Readout/CommitTarget/Identity/LocalSchedule;metad → MethodSpec + CommitTarget.tables);方法类按上节
   "方法侧对接"加 `log_names` / `new_log_records()` / `MethodError.code`。`identity.json` 的 cvs/biases 节
   由你们的 `Identity` 实现产出(原来 `_cv_identity`/`_bias_identity` 的输出原样搬进
   `identity_sections()`),结构不变。
3. **对账**:本文件的 sha256 是 2026-11-18 快照;你们仓当天之后继续改动,切导入时以测试为准对账
   (RUNTIME_DESIGN §5 预见的分叉,设计上由 R5 一次性收敛)。
4. **两条腿**:切换期间你们保留自己的副本,测试全部通过并由用户同意后才删(R5)。

MOLINK 侧的等价回归已经移植并在本仓常绿(`tests/runtime/`,31 个测试;判据与你们的测试逐条对应,
fixture 是合成 8 粒子 Reference 系统——ala2/TorchForce 的力侧夹具属方法侧,未搬)。
