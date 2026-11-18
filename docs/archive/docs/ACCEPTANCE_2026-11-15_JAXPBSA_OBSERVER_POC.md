验收基准：`docs/JAXPBSA_OBSERVER_DESIGN.md`（主体设计稿，已全文读完）+ `docs/JAXPBSA_CONNECTOR_ZCODE.md`（连接器思路稿，已全文读完）+ `docs/CONTRACT_v0.2.md` §2–§5、§7–§8

> **已封存(2026-11-16,按代码核实后清理;用户"完全清理")。不读、不当现状;见 `docs/archive/README.md`。**

# JAXPBSA observer 连接器 PoC 验收（2026-11-15，Claude，kasuga 窗口）

- 被验收物：ZCode 写的 PoC，原在 `/home/ruigengji/poc_2026-11-15_molink_observer/`，用户让审查后挪入，现在 `experiments/2026-11-15_jaxpbsa_observer_poc/`（下称 `<poc>/`）。
- 用户原话（2026-11-15）："然后那面 给你 jaxpbsa 接口搞完了"；"我接口 在 /home/ruigengji/poc_2026-11-15_molink_observer/ 你可以整个 审查玩了之后 mv 挪进来了"；
  "可以 那么你直接mv进去"；"你不验收一下"；"继续完整验收"。
- 验收脚本与产物：`experiments/2026-11-15_jaxpbsa_observer_acceptance/`（`a2_s4.py`、`out/`）。PoC 目录、molink 主线、JAXPBSA 仓都没有改动。
- 判定是 Claude 的验收结论，不是用户决定；各"偏离 / 未实现 / bug"改不改由用户裁决（PoC 是 ZCode 写的，本窗口只报告）。

## 0. 修复后状态(2026-11-15 晚,先读这里)

用户:"已经 handoff 给你了"(对"改不改、谁改")→ 本窗口修了 B1–B6、P4、P7、P13、P18(manifest 如实写 per_run),
每处配测试(新 10 个在修复前代码上全部失败、修复后通过;PoC 全套 50 passed)。**真实体系复验(§8)**:JAXPBSA 推荐配置
(1000 帧 pilot 定尺)经 PoC 自带 `write_instance_files` 直接跑通,6 帧 20 列逐位相同;flag 分支(margin_min = 1000 Å)两条通路逐行一致、逐位相同。
**A3(§9,用户"5090 跑起来 给你了")**:5090 上 MOLINK 通路与 JAXPBSA `AsyncPBSAReporter` 的 MD 吞吐分不出差别(间隔 5000:中位 1309.9 vs 1311.2 ns/day,
相对 baseline 开销 9.95 % vs 9.86 %;间隔 25000:1.77 % vs 1.44 %;两边 3 次重复范围重叠);A3 中发现并已修 B7(精度转发)、B8(持久编译缓存)。
B8 修复后复测:MOLINK 构建 29–41 s → 11.5 s(async 6.6–8.8 s)。
P14 已定:契约 §4.1 例子改为 `dtype: float64`(用户 2026-11-15"可以";依据见契约该节更正注)。
**resident 已实现**(用户"常驻进程 resident 做"):真实体系上第二个 reporter 构建 13.7 s → 0.00 s,结果逐位相同(`<poc>/RESULTS.md` §7)。
**仍待定**:ZCode 稿 §8 其余路线问题(通道、正式版两文件谁写);用户新要求"编译器调整它和正常 MD 的资源占用"的范围。下面 §1–§7 是修复前的验收原文,保留作记录。

## 1. 结论(修复前)

- **可用，数值通路正确**：真实体系 S4（溶剂化 23847 原子、溶质 1835、配体 180）上，6 个已存帧经 MOLINK 通路写出的 CSV 与 JAXPBSA 同步
  `PBSAReporter` 的 CSV **20 列逐位相同**；S1（PDB 回读半径）在 S4 上逐位相同；PoC 自带测试 40/40 通过。
- **但按原样不能直接用于真实体系**：PoC 的 `write_instance_files` 在任何"溶质只是体系一部分"的溶剂化体系上抛 `ValueError`（§4 B1）；
  JAXPBSA 推荐的网格定尺参数 `pilot_coords_A`（数组）经纯 JSON config 传不过去（§4 B2）。A2 是绕开这两点做的（脚本自己写实例文件、改用标量
  `fluctuation_allowance`），绕法见 §5。
- 设计要点 18 条：符合 11、部分 / 有偏离 4、未实现 3（§3）。另有 bug 6 条（§4）。

## 2. 设计要点（出处）

| # | 要点 | 类别 | 出处 |
|---|---|---|---|
| P1 | 只做 observer + lagged + sidecar + python_callable 一种组合 | 范围 | 11-07 稿 §2.1 |
| P2 | manifest / 实例配置 / 每帧数据三样分开；timing 只给默认值、实例可覆盖；atoms 只在实例 | 硬约束 | §2.2 |
| P3 | ObserverReporter：间隔网格、不折周期盒、子集、单位换算、有限值、积压策略、poll、close(timeout) 可重试、遗弃兜底 | 硬约束 | §2.3 |
| P4 | worker 环境在解释器启动前设好；线程数；MPS 先查后设；共卡时框架预分配必须关 | 硬约束 | §2.3；契约 §3.6 |
| P5 | worker 按入口字符串导入 `build(config)`，循环处理帧 | 硬约束 | §2.3、§2.4 |
| P6 | 返回只放标量；字段与 manifest 不符第一帧报错 | 硬约束 | §2.4 |
| P7 | 违规由模块判、经 flag 告诉 runtime；flag 模式"记数、首次打印、照常写盘"，raise 模式报错 | 硬约束 | §2.4 |
| P8 | 首帧尺寸检查改由模块给参考尺寸 | 硬约束 | §2.4 末条；ZCode §3 第 4 条 |
| P9 | 进程间不传 pickle：初始化 JSON、每帧 JSON 头 + 原始 float64、版本号；socketpair；新解释器 | 硬约束 | §2.5；契约 §2 |
| P10 | 实例配置只含路径与数值；JAXPBSA 从"传对象"改为"传文件路径"，侧提供写文件的小函数 | 硬约束 | §2.5、§3 第 1 条 |
| P11 | runtime 列、`meta.json` 标注、CLOCK_MONOTONIC | 硬约束 | §2.6；契约 §3.3 |
| P12 | 两条入口并存，JAXPBSA 现有文件一个不改 | 明确不做 | §2.8、§3 第 3 条 |
| P13 | ZCode 列的五个"照搬不能顺手改"的细节 | 硬约束 | ZCode §3 |
| P14 | 步 1：契约 §4.1 manifest 过校验，改 policy / kind 报错 | 验收 | §4 步 1 |
| P15 | 步 2：照搬 14 个行为测试 | 验收 | §4 步 2 |
| P16 | 步 3 / A2：`build` 结果与 `OnlineMMPBSA.__call__` 同帧一致；同一组已存帧，MOLINK 通路 vs 同步 `PBSAReporter` 逐列 | 验收 | §4 步 3、A2 |
| P17 | S1 第 2 条：拓扑走 PDB 回读后半径一致 | 验收 | §5 风险 2；ZCode §5 |
| P18 | A3 开销对照 / A4 接入工作量；`startup.reuse: resident` | 验收 / 范围 | §4 A3、A4；契约 §3.9 |

## 3. 逐条对照

| # | 判定 | 证据（file:line） |
|---|---|---|
| P1 | 符合 | `<poc>/molink_poc/manifest_check.py:50-152` |
| P2 | 符合 | `<poc>/molink_poc/runtime.py:203-227`；`manifest_check.py:158-209` |
| P3 | 符合 | `runtime.py:381-472`（`describeNextReport` 第 6 位 False = 不折周期盒，`:387`） |
| P4 | **偏离** | 环境、线程、MPS 符合（`runtime.py:54-95`）；但原版无条件设 `XLA_PYTHON_CLIENT_PREALLOCATE=false`（JAXPBSA `online_async.py:85`），PoC 只在 manifest 写了 `env_before_start` 时才设（`runtime.py:68`）。实测：去掉 `env_before_start` 的 manifest 仍过校验。契约 §3.6 把"共卡关预分配"定为 runtime 的仲裁职责 |
| P5 | 符合 | `<poc>/molink_poc/worker.py:149-214` |
| P6 | 符合 | worker 首帧 `worker.py:135-147,189-191`；父进程首条记录 `runtime.py:116-122` |
| P7 | **部分** | 记数（`runtime.py:369`）、照常写盘、raise 符合；**"首次打印"未实现**（原版 `online.py:483-487`） |
| P8 | 符合 | `worker.py:163-170`、`runtime.py:416-421` |
| P9 | 符合 | `<poc>/molink_poc/channel.py`；`runtime.py:260-277,330-333` |
| P10 | **部分** | config 只含路径与数值、JSON 校验符合（`manifest_check.py:201-208`）；但"写文件的小函数" `write_instance_files` 在溶剂化体系上失败（§4 B1），且数组型分析器参数无通路（§4 B2） |
| P11 | 符合 | `runtime.py:48-49,297-305`；`worker.py:186-202`。S4 实测 `out/molink.csv.meta.json` 的 timing = `{policy: lagged, interval_steps: 25000, max_pending: 6, on_backlog: error}` |
| P12 | 符合 | `/home/ruigengji/JAXPBSA/jaxpbsa/` 无新增或改动文件（`ls`；`online_async.py` 10-24、`_online_worker.py` 10-05） |
| P13 | **4 符合、1 偏离** | 队列 `max_pending+1`（`runtime.py:254`）、初始化失败不杀子进程（`:288-296`）、`ref_extent`（P8）、间隔网格（`:386`）符合；PYTHONPATH 把包根插在 `sys.path` 前（`:73-76`），原版严格保持 `sys.path` 原序（`online_async.py:88-93`） |
| P14 | **偏离（待用户定）** | PoC 自己的 manifest 通过、改 policy / kind / adapter 等 12 种报错（`<poc>/tests/test_manifest.py:35-56`）；但契约 §4.1 原例 `dtype: float32` 会被拒（`manifest_check.py:90`）——即 ZCode 稿 §4.2 提议改契约那处。v0.1 单测不涉及（主线校验器未动） |
| P15 | 符合 | `<poc>/tests/test_runtime.py` 14 条照搬（docstring 标 1/14…14/14）+ 5 条 PoC 自有；全过 |
| P16 | **符合（有绕法）** | 两原子：`<poc>/tests/test_jaxpbsa_entry.py:150-197`。**真实体系（本次补）**：S4、6 个已存帧（`S4_dry.dcd` 第 0/2000/4000/6000/8000/9999 帧），MOLINK 通路 CSV vs 同步 `PBSAReporter` CSV 20 列逐位相同（`out/compare.json`）；绕法见 §5 |
| P17 | 符合 | 两原子（`test_jaxpbsa_entry.py:136-147`）；**S4（本次补）**：1835 个溶质原子 mbondi2 半径逐位相同（`out/s1.json`） |
| P18 | A4 符合；A3、resident **未实现** | A4：JAXPBSA 侧胶水 425 行 → 入口 + manifest 170 行（`<poc>/RESULTS.md` §2）。A3 未做（要大卡，JAXPBSA 规定 4090/5090 只跑有决策后果的实验，需先报计划）。两份 manifest 都写 `startup.reuse: resident`、校验器接受，但每个 reporter 起一个新进程（`<poc>/RESULTS.md` §4 自述） |

## 4. Bug（读码 + 实测；均未改）

| # | 内容 | 位置 | 怎么确认的 |
|---|---|---|---|
| B1 | **`write_instance_files` 用溶质参考坐标去写整个拓扑的 PDB**：溶质 ⊂ 体系时（所有溶剂化体系）抛 `ValueError: The number of positions must match the number of atoms`；两原子测试里溶质 = 全体系，没有暴露 | `<poc>/molink_poc/jaxpbsa_entry.py:254-256` | S4 实测（23847 原子拓扑 + 1835 个坐标） |
| B2 | **数组型分析器参数无通路**：`analyzer_kwargs` 只特殊处理 `pb_params`，其余原样进 JSON；JAXPBSA 推荐的 `pilot_coords_A`（[T,N,3]，`online_overhead.py` 用 1000 帧）传不过去，而 `OnlineMMPBSA` 要求 pilot / `fluctuation_allowance` / `padding` 三选一 | `jaxpbsa_entry.py:261-263`；JAXPBSA `online.py:224` | S4 上不给任一项时 `OnlineMMPBSA` 抛错（实测）；pilot 不是 JSON 可表示的规模 |
| B3 | 校验器遇非数字字符串抛异常而不是返回错误 | `manifest_check.py:75`（同类 `:122`、`:135`） | `interval_steps: "abc"` → `ValueError`（实测） |
| B4 | jsonl sink 不给输出路径也能过校验；推断运行时首条记录报错、close 时在当前目录写 `None.meta.json` | `manifest_check.py:199`；`runtime.py:127,155` | 校验部分实测；运行时部分只读码推断，未运行 |
| B5 | worker 收到的坐标是只读数组（`np.frombuffer`），原版是可写数组；分析器若原地改输入会报错 | `worker.py:184` | 读码；`OnlineMMPBSA` 在 A2 上未触发 |
| B6 | 原版 reporter 级 `margin_min`（覆盖 flag 阈值、校验有限非负，`online.py:386-401`）无对应实例项，只能经分析器参数 `margin_flag` 间接设、且无该校验 | `jaxpbsa_entry.py:317` | 读码 |

## 5. 真实体系 A2 / S1 怎么做的（`experiments/2026-11-15_jaxpbsa_observer_acceptance/a2_s4.py`）

- 体系与 JAXPBSA `scripts/online_overhead.py` 相同：`S4_solvated.pdb` + amber ff14SB / phosaa14SB / tip3p，PME 1.0 nm、HBonds；溶质 = 前 1835 原子（`S4_meta.json`），
  配体 = `ligand_idx`（180）；参考坐标 = `S4_prod_final.xml`。帧 = `S4_dry.dcd`（10000 帧）的 6 帧，×10 换 Å。
- 分析器参数两条通路相同：`fluctuation_allowance = 3.79 Å`（取自 `OnlineMMPBSA` 报错引用的 RESULTS §16.9："S4 上单帧比 10 ns 轨迹欠 3.79 Å"）；
  网格 161×161×193、配体 225×193×225（两条通路的 sizing 一致）。**没有用 JAXPBSA 推荐的 pilot 定尺**（B2）。
- 同步通路：JAXPBSA 原版 `OnlineMMPBSA` + `PBSAReporter(on_violation="flag")`，逐帧 `report`。跑两次（各自新进程）：同一通路重复的差 = 噪声参照。
- MOLINK 通路：PoC 原样的 `ObserverReporter` + `jaxpbsa_observer.yaml` + `build`；**实例文件由验收脚本写**（同 `write_instance_files` 的文件集，
  但 PDB 用全体系坐标），因为 PoC 的 `write_instance_files` 在 S4 上失败（B1）。
- 比较同一物理量：两份 CSV 的 `step`、`time_ps` 与 18 个模块字段逐列。
- 结果：同步重复 vs 同步 = 0（该体系上这条路径是确定的）；**MOLINK vs 同步 = 0（20 列、6 帧逐位）**。两边都无 flag（同步 "无 flag"、MOLINK 6 行 flag 空），
  所以真实体系上 **flag 分支未被触发**——flag 的行为只在 PoC 的假分析器测试里验证过。
- 耗时（181 2080 Ti，启动前 GPU 0 %）：每条通路约 100 s（大部分是编译），PBSA 约 350 ms / 帧；MOLINK 通路 `max_latency` 2.2 s（6 帧连发、排队所致）。
- S1：`write_files` 写出的溶剂化 PDB 回读（23847 原子），`assign_radii(mbondi2)` 的溶质部分与原 Topology 逐位相同（`out/s1.json`）。
- `out/instance_files/`、`out/s1_files/` 是可再生的中间文件（system.xml + 全体系 PDB，各数 MB），不需要提交。

## 6. 测试、接口、阈值（最后看）

- PoC 自带测试：40 passed（`openmm_dev`，181，`--basetemp` 放 scratchpad、不写缓存；挪入前 62.6 s）；挪入后快测（不含 jax）38 passed。pytest 通过不作正确性证据，
  正确性以 §5 的逐列对照为准。
- 接口：入口 `build(config) -> analyze(coords) -> dict`，元数据经函数属性（`ref_extent` / `warmup_time_s` / `metadata`）回传——与设计稿 §2.4 一致；
  字段名与 JAXPBSA `PBSAReporter._CSV_FIELDS` 的 18 个模块字段同名同序（`online.py:379-383`）。
- 阈值：PoC 没有新增数值判据；A2 两原子测试沿用 JAXPBSA 的 rtol 1e-10；真实体系对照以"同一通路重复的差"作参照（本次为 0），没有另设阈值。

## 7. 待用户决定

1. ~~B1、B2（真实体系必需）、P4、P7 及 B3–B6 改不改、谁改~~ **已定并已修（用户："已经 handoff 给你了"）**，见 §0、§8。
2. ZCode 稿 §8 的路线问题：通道（socketpair 先行 vs 等 esc.v2）、CSV 由父进程写、dtype float64、正式版两个文件谁写、A3 用哪张卡。
3. ~~PoC 旧路径~~ 已改（`<poc>/README.md:24`、`RESULTS.md:4`）。

## 8. 修复后复验（2026-11-15 晚）

修复清单与测试见 `<poc>/RESULTS.md` §6。复验脚本同 §5（`a2_s4.py`，环境变量 `A2_CFG` 选配置；`run_recheck.sh`），181 2080 Ti，启动前 GPU 0 %。

| 项 | 配置 | 结果 | 产物 |
|---|---|---|---|
| PoC 全套 | — | 50 passed（新 10 个在修复前代码上全部失败） | — |
| S1（PoC 自带 `write_instance_files`，溶剂行填 0） | prod | 1835 个溶质原子半径逐位相同；回读 23847 原子 | `out/s1_prod.json` |
| A2 生产配置 | prod：`pilot_coords_A` = `S4_dry.dcd` 前 1000 帧（同 `online_overhead._pilot`），经 `.npy` 传（B2）；实例文件由 PoC 自带函数写（B1） | sizing 来源"pilot 1000 帧"、网格 161³（两条通路同）；6 帧 20 列**逐位相同**；两边都无 flag；同步 250 ms / 帧 | `out/{sync,molink}_prod.csv`、`out/compare_prod.json` |
| flag 分支 | flag：网格同 §5（fluctuation_allowance 3.79 Å），`margin_min` = 1000 Å（同步 `PBSAReporter(margin_min=…)`；MOLINK 经 B6 的 module config） | 2 帧两条通路都被 flag、逐行一致；20 列逐位相同；两边都打印"首个被 flag 的帧"（P7） | `out/{sync,molink}_flag.csv`、`out/compare_flag.json`、`out/recheck_flag.log` |

- flag 分支初试 padding = 2 Å 不可行：`OnlineMMPBSA` 预热自检在参考帧 margin_A = −1.29 Å 时拒绝构建（JAXPBSA `online.py:304`，按设计配置错误要在 MD 前失败），见 `out/recheck.log` 末尾；改用 `margin_min` 逼出 flag。
- flag 消息文字两边不同（由模块生成，设计允许）；比较的是每帧是否被 flag。
- 修复前代码备份在本窗口 scratchpad，未入库；改动文件：`<poc>/molink_poc/{jaxpbsa_entry,worker,runtime,manifest_check,fake_entry}.py`、`<poc>/manifests/*.yaml`、`<poc>/tests/*.py`、`<poc>/README.md`、`<poc>/RESULTS.md`。

## 9. A3 开销对照(5090,2026-11-15 晚)

用户:"5090 跑起来 给你了";"对面是冒烟的。。。"(对 fulda 上他人进程的说明)。脚本 `experiments/2026-11-15_jaxpbsa_observer_acceptance/a3_overhead.py`,
设置照 JAXPBSA `scripts/online_overhead.py` 的 S4 路径(只读导入其常数与 `_pilot`):2 fs、298.15 K、Langevin 1 ps⁻¹,CUDA 默认属性;
pilot 定尺(1000 帧)+ 默认网格;先建 Context 再建 reporter;max_pending 2;两边都写 CSV;**都不开 MPS**(fulda 无 MPS daemon,
所以与 JAXPBSA 文档里 4090 + MPS 30 % 的数不同条件)。20 万步;变体 baseline / async / molink × 间隔 5000、25000;3 次重复、顺序轮转;每次一个新子进程。
21:09 由 `a3_fulda_when_free.sh` 在 GPU 无他人进程时启动(21:04 第一次启动时有他人冒烟进程 1144465,本窗口按 PID 停掉自己的 3 个进程,未写出结果,见 `pids.txt`)。
产物 `out/a3_fulda.jsonl`(15 行)、`out/a3_fulda.log`;181 冒烟 `out/a3_smoke_181.jsonl`。

| 间隔 | 通路 | MD ns/day 中位(3 次范围) | 相对 baseline 中位开销 | 含排空 ns/day 中位 | max_latency_s | drain_s | 报告 / 提交 / 跳过 |
|---|---|---|---|---|---|---|---|
| — | baseline | 1454.6(1454.0–1457.5) | — | — | — | — | — |
| 5000 | async | 1311.2(1305.5–1313.3) | 9.86 % | 1286.1 | 0.086–0.088 | 0.42–0.51 | 40 / 40 / 0 |
| 5000 | molink | 1309.9(1308.3–1318.4) | 9.95 % | 1285.1 | 0.083–0.086 | 0.50–0.54 | 40 / 40 / 0 |
| 25000 | async | 1433.6(1422.4–1434.2) | 1.44 % | 1409.0 | 0.083–0.086 | 0.41–0.44 | 8 / 8 / 0 |
| 25000 | molink | 1428.9(1423.1–1433.6) | 1.77 % | 1395.1 | 0.085–0.089 | 0.51–0.59 | 8 / 8 / 0 |

- MD 吞吐:两条通路 3 次重复的范围在两个间隔下都重叠,本数据**分不出差别**;差 0.1–0.3 个百分点在重复间离散(约 0.8 %)以内。
- 结果延迟(`max_latency_s`)两边相同(约 0.085 s);排空(`drain_s`)MOLINK 多约 0.1 s(关停时多一次 meta.json 写与 socket 收尾,未逐项核实)。
- **reporter 构建时间(MD 计时外)**:async 32.5 → 12.8 → 7.8 → 6.9… s(逐次下降),MOLINK 一直 28.7–41.0 s。原因已核实:原版 worker 的 `_OnlineFactory` 先
  `set_precision(父进程精度)` 再 `enable_compilation_cache(cache_dir)`(JAXPBSA `online_async.py:61-65`),PoC 的 `build` 两件都没做——
  **B7**(精度不转发:默认精度下无影响,A2 逐位相同即证;父进程改了精度时 worker 不跟)、**B8**(不开 XLA 持久编译缓存:每次冷编译)。
  **已修**:`write_instance_files` 记下父进程精度(`precision`)与可选 `cache_dir`,`build` 按原版顺序调用两者;测试 `test_precision_and_compile_cache_forwarded`
  (修复前失败、修复后通过);PoC 全套 51 passed。
- **B8 修复后复测**(用户"补一下";21:31 启动前 fulda 单独查过负载:GPU 0 %、无计算进程;`out/a3_fulda_b8.jsonl`,间隔 25000、5 万步、2 次):
  reporter 构建 MOLINK 11.51–11.56 s(修复前 28.7–41.0 s),async 6.64–8.82 s;分析器预热两边都是 4.0–4.1 s(编译缓存都命中,编译成本已拉平);
  MD 吞吐两边 1437–1443 ns/day。剩下约 3–5 s 推测来自 MOLINK 通路的实例文件 I/O(2 MB system.xml、23847 原子 PDB 的写与重新解析、44 MB pilot `.npy`)
  ——async 直接 pickle 对象;未逐项计时。
- 不设通过线(设计稿 §4 A3)。

## 未确认（Claude 推断）

- B4 的运行时后果（首条记录报错、写出 `None.meta.json`）只由读码推出，没有运行（已修：校验器现在拒绝这种实例）。
- B5 只是行为差异，"分析器原地改输入会报错"未构造用例验证；`OnlineMMPBSA` 在本次 6 帧上没有触发。
- "S4 上同步通路重复运行逐位相同"只覆盖本次 6 帧、同一张 2080 Ti；换卡或换 JAX 版本是否仍确定，未测。
- A3 里 MOLINK 排空多约 0.1 s 的原因(meta.json 写、socket 收尾)是推测，未逐项计时。
- B8 修复后 MOLINK 与 async 构建时间还差 3–5 s，归因于实例文件 I/O 与 PDB 重新解析：推测，未逐项计时。
