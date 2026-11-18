# RESULTS:JAXPBSA 连接器 POC(2026-11-15,ZCode,181,CPU)

对应 `molink/docs/JAXPBSA_CONNECTOR_ZCODE.md` §6 步 1–3。全部在
`~/poc_2026-11-15_molink_observer/`(独立临时目录;2026-11-15 已挪入 `molink/experiments/2026-11-15_jaxpbsa_observer_poc/`);molink 仓、JAXPBSA 仓
一行未动(两边只读)。环境:`openmm_dev`(生产,只读使用:跑测试,没装/卸/改任何包)。

## 1. 测试(全绿)

| 批 | 命令 | 结果 |
|---|---|---|
| 步 1+2(校验器 + 行为) | `pytest tests/test_manifest.py tests/test_runtime.py -q` | **38 passed,2.49 s** |
| 步 3(真分析器 A2) | `pytest tests/test_jaxpbsa_entry.py -q` | **2 passed,17.93 s** |

- 步 2 的 38 个里含:JAXPBSA `tests/test_online_async.py` 的 14 个算法无关行为测试逐条照搬(编号对应关系写在各测试 docstring),外加 POC 特有的 Wire 回返(不传 pickle)、第一帧字段不符报错(多/缺字段)、meta.json 标注(policy/interval/worker_config/final 计数)、nm 单位换算。
- 步 3 的 2 个:
  - **A2 原型**:同一帧上,worker 里的 `build→analyze` 与父进程直接构造的 `OnlineMMPBSA.__call__` 逐字段一致(rtol 1e-10;含 `solver_iters` 拆 `iter_c/r/l`、"文件路径→对象"在父进程里的 build 对照);沿用 jaxpbsa `test_real_analyzer_in_child_matches_synchronous_result` 的判据与体系(两原子、h=1.0、padding=8.0、jacobi)。
  - **S1 第 2 条一次性检查**:拓扑走 PDB 回读后 `assign_radii`(mbondi2)与原对象逐位一致——"换传文件路径"的主要数值风险,冒烟规模通过(两原子;真实体系的风险见 §4)。
- jax 的 "plugin not compatible" warning 为 openmm_dev 已知情况(双 dist-info),不影响结果。

## 2. A4:接入工作量(POC 口径)

| 项 | 行数 |
|---|---|
| 被认领的 JAXPBSA 胶水(`online_async.py` + `_online_worker.py`) | **425** |
| JAXPBSA 侧将来要留的(正式版):入口 `molink_entry.py` + `molink_manifest.yaml` | **121 + 49 = 170**(POC 版含 sys.path hack 与注释,正式版只会更短) |
| MOLINK 侧新写的(Python):校验器 209 + 通道 83 + runtime 472 + worker 123 = 887(通用,第二使用者直接复用) | 887 |
| 测试(不是接入工作量):24 个测试函数 + 假入口 85 行 | — |

即:JAXPBSA 侧从"自己维护 425 行调度胶水"变成"170 行入口+manifest,数值与违规判定都留在算法侧"。(A4 正式口径按定位稿 §3.2,待 R3 换 esc.v2 后再定稿。)

## 3. 踩的坑(本 POC 内,已修)

1. **Wire header 读取语义**:填 header 缓冲时按"凑满 n 字节"收,短消息后第二个 `recv` 死等 → 父子进程双卡。修法:header"有多少读多少"(`_recv_some`),只有 payload 按精确字节数(`_recv_exact`)。第一次跑 38 个测试里 37 个其实已经能过,就这一个是真死锁。
2. **on_backlog 词表**:JAXPBSA 原文是 `raise`,契约 v0.2 §3.3 是 `error`。POC 对齐契约(`error|skip`),第一版 runtime 里残留了 `== "raise"`,被积压测试抓住。

## 4. 与设计稿的偏离 / 已知边界

- **CSV 由父进程写**(本稿 §4.1,与 11-07 稿 §2.3 不同,待用户裁决):pump 线程收到即写、立即 flush,不等用户 poll——"跑几小时崩了不丢已算帧"的行为经测试 10 验证不变;worker 侧因此除入口外零 MOLINK 依赖。
- **dtype float64**(本稿 §4.2):manifest 按实际通路写 float64,契约 §4.1 例子的 float32 待下次改契约时更正。
- **collected_at_step 语义**:pump 写盘那一刻父进程的 MD 步数(新列,契约 §3.3 的 produced_at_step 对应物);结果到达与 MD 回调是两个线程,测试按两个可能值断言。
- **PDB 回读只做了两原子冒烟**:真实体系(蛋白+配体,原子名/残基名/二硫键)的回读风险仍在,进正式版前要在真实体系上再跑一次 S1 第 2 条。
- **jsonl sink** 实现了但只测了 csv;**A3 开销对照**未做(要大卡,按规矩先报计划表等"跑");**R3 换 esc.v2 通道**未做(传输已收在 `channel.py` 一个文件里,信封字段 run_id/seq/step + 原始 float64 与 esc.v2 核心同构)。
- **每 worker 一个新解释器**:38 个测试 2.5 s,说明 `-m molink_poc.worker` 启动(numpy + 本包)在热缓存下 ~50 ms/进程;`startup.reuse: resident` 的常驻复用还没做(契约字段已认)。

## 5. 没做的事(照规矩)

- 没碰 molink 仓与 JAXPBSA 仓(包括 `molink/manifest.py`、CLAUDE.md、TODO)。
- 没动环境(openmm_dev 只读跑测试)。
- 没跑 GPU、没跑大卡。
- 合入主线/正式版(`molink/runtime/` 包、`jaxpbsa/molink_entry.py`)等用户发话。

## 6. 验收后修复(2026-11-15,Claude,kasuga 窗口)

用户:"已经 handoff 给你了"(对验收报告里"改不改、谁改")。验收文档 `molink/docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md`;
修复前代码备份在本窗口 scratchpad(未入库)。编号对应验收文档。

| # | 问题 | 修法 | 位置 | 测试 |
|---|---|---|---|---|
| B1 | `write_instance_files` 拿溶质坐标写全拓扑 PDB,溶剂化体系上抛 ValueError | 新参数 `full_positions_A`;不给时溶质行填参考坐标、其余填 0(PDB 只用来回读 Topology) | `molink_poc/jaxpbsa_entry.py` | `test_write_instance_files_on_solute_subset` |
| B2 | 数组型分析器参数(`pilot_coords_A`)经 JSON 传不过去 | ndarray 存 `kw_<名>.npy`,config 写 `{"npy": 路径}`,`build` 读回 | 同上 | `test_array_kwargs_and_margin_min_pass_through_files` |
| B6 | 缺原版 `margin_min`(flag 阈值覆盖) | module config 加 `margin_min`;缺省 `analyzer.margin_flag`;须有限非负 | 同上 | 同上 |
| B5 | worker 给分析器只读数组 | `np.frombuffer(...).copy()` | `molink_poc/worker.py` | `test_worker_gives_writable_coordinates`(假入口加 `inplace`) |
| P4 | runtime 不强制关 JAX 预分配 | `_FRAMEWORK_ENV`:`framework: jax` 时在 manifest 环境之后强制 `XLA_PYTHON_CLIENT_PREALLOCATE=false` | `molink_poc/runtime.py` | `test_jax_framework_forces_preallocation_off` |
| P7 | flag 模式缺"首次打印" | `poll()` 里第一帧被 flag 时打印 step 与原因 | 同上 | `test_first_flagged_frame_is_printed` |
| P13 | PYTHONPATH 把包根插在 `sys.path` 前 | 父进程 `sys.path` 原序在前,包根追加在后 | 同上 | `test_pythonpath_keeps_sys_path_order` |
| B3 | 校验器遇非数字抛异常 | `_pos_int()`(`numbers.Integral`、非 bool、≥ 1) | `molink_poc/manifest_check.py` | `test_non_integer_fields_are_reported_not_raised` |
| B4 | jsonl 不给路径也过校验 | csv / jsonl 都要求 `outputs.records.path` | 同上 | `test_jsonl_sink_requires_path` |
| P18 | manifest 写 `startup.reuse: resident` 但没实现 | 两份 manifest 改为 `per_run`(如实) | `manifests/*.yaml` | — |
| B7 | worker 不继承父进程 jaxpbsa 精度(原版 `from_system` 显式转) | `write_instance_files` 记 `precision`(缺省父进程 `jaxpbsa.dtype()`),`build` 先 `set_precision` | `molink_poc/jaxpbsa_entry.py` | `test_precision_and_compile_cache_forwarded` |
| B8 | worker 不开 XLA 持久编译缓存(A3 实测 MOLINK 每次冷编译 29–41 s,async 命中后约 7 s) | `build` 恒调用 `enable_compilation_cache(cache_dir)`(同原版顺序);`cache_dir` 可选 | 同上 | 同上 |

- 全套:`pytest tests -q` → **51 passed**(原 40 + 新 11;`openmm_dev`,181)。新 11 个测试在修复前代码上**全部失败**(逐条确认会抓到对应问题)。
- B7 / B8 是 A3(5090 开销对照)里发现的,见验收文档 §9;A3 本身 MOLINK 与 async 的 MD 吞吐分不出差别。
  B8 修复后 5090 复测:reporter 构建 29–41 s → 11.5 s(async 6.6–8.8 s;分析器预热两边都 4.1 s)。
- 未改:契约 §4.1 例子的 float32(ZCode 稿 §4.2,路线决定)、通道(socketpair vs esc.v2)、resident 实现——待用户定。A3 已做(验收文档 §9)。

## 7. 常驻进程 resident(2026-11-15,Claude)

用户:"然后  常驻进程 resident 做  毕竟 jaxpbsa是 一个在线的 东西"。契约 §3.9:`startup.reuse: resident` = 一个作业只起一次进程,连续接任务。

- worker(`molink_poc/worker.py`):一个进程接多个会话——每个 reporter 发一次 `init`,结束发 `release`(回池,进程留着)或 `shutdown`(退出)。
  `init` 的 entry 与 config(按 JSON 内容逐字比较,不用 hash)与上个会话相同时直接复用已建好的分析器;不同就在本进程里重建。
- runtime(`molink_poc/runtime.py`):常驻 worker 池。只复用环境逐项相同的空闲 worker(环境变量只能在进程启动前设);reporter 关闭时排空后回池;
  出过错的 worker 不回池;同时活着的 reporter 各用各的进程;作业退出时 atexit(或显式 `shutdown_resident_workers()`)逐个正常关停,不强杀。
  meta.json 记 `startup`(reuse、worker_pid、是否来自池、分析器是否复用)。
- `manifests/jaxpbsa_observer.yaml` 改回 `startup: {reuse: resident}`;`fake_observer.yaml` 保持 per_run(行为测试按"一次 reporter 一个进程"断言)。
- 测试 `tests/test_resident.py` 7 个(同配置复用进程与分析器、改配置同进程重建、出错不回池、并发各用各的、环境不同不复用、per_run 不进池、meta 记录);
  全套 **58 passed**。
- 真实体系(S4、pilot 生产配置、181;`../2026-11-15_jaxpbsa_observer_acceptance/resident_s4.py`、`out/resident_{per_run,resident}.json`):
  同一 Python 进程里先后两个 reporter——per_run 第二个仍要 13.74 s(新进程、重建),**resident 第二个 0.00 s**(同一进程、分析器复用);两次结果逐位相同。

## 8. 转正(2026-11-16,Claude)

用户:"你整理好了  就行 保持 对openmm-ES 等外围支持  不变"。代码拷到 `molink/observer/`(runtime.py → reporter.py,manifest_check.py → manifest_v02.py,jaxpbsa_entry / fake_entry → entries/),测试拷到 `tests/observer/`(文件名加 `test_observer_` 前缀);改的只有包名与路径。新位置 58 passed,molink 全套 125 passed。**本目录原样保留作证据**(验收脚本仍 import `molink_poc`),以后改代码改 `molink/observer/`。
