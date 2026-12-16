# MOLINK 项目状态（STATE）— 2026-12-16

> **当前分工（12-16）**　所有增强采样问题交给 openmm-ES，包括 CV、偏置、MetaD 时序、应用接入和科学验证。MOLINK 负责通用编译、模块执行、调度、恢复与部署。已有采样实现保留兼容，历史实验不形成新的采样开发任务。详见[当前施工顺序](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)。

> 用户原话（2026-12-09）："你先写state"（上一版 2026-12-05，用户原话"写state"）。本文件一页总览项目到哪了。施工细节与证据看各行给出的 `experiments/…/RESULTS.md`、最新交接 [`HANDOFF_2026-12-04.md`](HANDOFF_2026-12-04.md) 和 [`INDEX.md`](INDEX.md)；与用户最新原话冲突时以原话为准。
> 接手阅读顺序：项目根 `CLAUDE.md`（环境表、硬规矩）→ 本文件 → 要接的那一行的 RESULTS.md。`docs/archive/` 已封存，不读。
> 状态标记：✅ 完成　🟡 部分完成　❌ 未开始　⏳ 已做、待用户确认
> 本文件由 kasuga 窗口 molink-49 写。12-07 ～ 12-08 这个窗口做的 6 件事（§3）都复跑过、有证据；标【未核实】的行只按文档转述，没有复跑。

## 0. 重要

- **提交草稿（2026-12-16 核对；用户："你慢慢写 commit 草稿"）**：草稿 1–5 已于 2026-12-12 提交（见 `.git/logs/HEAD`）。剩下的 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13 → 14 → 15 → 16 → 17 都没执行，顺序与说明见 `.commit_drafts/2026-12-08_2245_0_ORDER.md`。跨提交的文件用 `.commit_drafts/stage/`、`stage/1216/` 下的快照暂存。每个提交时刻的 Python 代码树都在 `stage/verify/S9…S15` 里搭出来跑过测试。`*.bak_2026121*` 和 `registry_v3_20261216/` 是备份，不提交。
- **kasuga01 上 fulda 写的文件可能读到旧内容**：kasuga01 挂 `/home/ruigengji` 用的是 `nocto` 加 6 小时属性缓存。12-16 实测 `fulda/registry/` 普通读取读到的还是 12-07 的 v3 内容，直接读取（`dd iflag=direct`）后才刷新。执行草稿 16 前先跑 `md5sum --quiet -c .commit_drafts/stage/verify/nfs/fulda.md5`。
- **路线 B 的正式代码已经提交**（`cd0648a`、`e4c7e39`、`0bb5cb4`）。上一版 STATE 写的"未提交"已过时。
- **运行 cuEquivariance 模型必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**，写在运行脚本里，不写进代码（用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。这是 cue 0.10.0 未公开的变量，升级 cue、换模型或换架构后要重新验证（`experiments/2026-12-04_cueq_cache/RESULTS.md`）。
- **fulda 跑 cueq 要用本地盘副本** `/home/cyanus/molink_rt/`，环境设置照 `experiments/2026-12-04_cueq_cache/fulda_local.sh`。给 fulda 的二进制要用 conda 编译器编：kasuga01 系统 g++ 编出的产物要求 AVX-512，fulda 跑不了。
- **工作区里有不是本窗口改的文件**：`sdk/examples/tool_s/reference.py`（12-16 12:20 修改），没有放进任何草稿。

## 1. 一句话

三层底座（MOLINK runtime、KERNELCRAFT、HamiltonianIR）与 JAX 力模块底座都已可用。12 月 3 日清单里的代码项，这两天都已动过：
- 两处续跑 bug 已修；
- 力模块准入 H2 已在 pair_mlp 和 DPA4 两个模型、2080 Ti 和 5090 两张卡上走通；
- JAX 边容量溢出改为在提交前检查；
- KERNELCRAFT 二面角共享计算做完，但小规模下更慢，默认关闭；
- KERNELCRAFT 模块支持三斜盒，设备端错误会传回（12-09）。

路线 B 的 MACE 每步时间在 5090 上 1.914 → 1.785 ms（−6.2%）。

## 2. 各部分状态

| 部分 | 状态 | 已有 | 剩余 |
|---|---|---|---|
| **MOLINK 通用 runtime** | 🟡 | 段循环、联合 checkpoint、`molink run`；C1–C3 二进制帧；openmm-ES 生产作业已用共享 runtime。**12-07**：`resume_from` 先校验后切换；`molink run` 的 checkpoint 按步编号。**12-08**：提交前检查登记表 `molink.runtime.commit_checks`（见 §3） | R5 收尾在 openmm-ES 侧【未核实】。已知边界（没修）：截断的 Reference `.chk` 能被 OpenMM 正常加载，查不出；`state.json` 指名的 `.chk` 缺失时 `molink run` 会从头开始（原有行为） |
| **MOLINKForce / abi.module** | ✅ | 多模块 `addModule`、邻居表共享、异步执行、primary-context shim | B6 表分段更新：独立构建已测，完整作业成本待测（`PLAN_2026-12-03` §5）【未核实】 |
| **KERNELCRAFT** | 🟡 | V0、V1；宿主内力区域、融合、三方选择；二面角与 sin/cos 算子。**12-08**：二面角共享模板（ABI 13，`torsion_cse`，**默认关**）。**12-09**：ABI 14，模块支持 OpenMM 约化三斜盒；设备守卫标志传回（下一次评估报错 + 提交前检查）；测试 374 passed。12-15 已完成可更新表与完整作业对照，12-16 已接入模块入口（§6） | 通用共享计算、融合选择、构建兼容性与执行器边界 |
| **HamiltonianIR** | ✅ H1、H2 | observer 准入 H1。**12-07**：力模块准入 H2（ADR-008，已接受）；容差策略 `force_provider_gpu_v3`；测试 292 passed | 能量类检查用的是相对总能量的比例，DPA4 这种含参考能的模型（\|E\| 约 2e7 kJ/mol）换成绝对值偏松（约 100 kJ/mol），要收紧得改度量；`energy_zero` 只声明、不验证；运行前核对用登记的 System 文件，不比对 driver 现场建的 System |
| **JAX 力模块底座** | ✅ | 导出、`jax_mlp` 模块、`JaxForce`；pair_mlp、DPA4、MACE。**12-08**：边容量溢出的提交前检查 | 新模块库只编在 `experiments/2026-12-08_jax_overflow/build/`，现有作业引用的旧库没换，fulda 要另用 conda 编译器编；2080 Ti 上 DPA4 的性能差距没拆；A3 判据、A4 融合净开销【未核实】 |
| **路线 B：cuEquivariance** | ✅ B0–B3 | MACE-OFF24 medium，5090 A4 计时：cueq 1.914 / 纯 JAX 6.575 / openmm-ml + mace-torch 26.80 ms/步。**12-07**：`pair_radial="index"` 后为 1.785 ms/步 | 每步削减第 2 项（收紧边容量 C2）、第 3 项（skip_tp 按元素取权重）；torch_cueq 对照臂；MACE 适配器转进 `molink/jaxmlp/models/`；多卡（用户："这个真的测不了"） |
| **论文** | 🟡 | `PAPER_DRAFT_v5.md`（12-06，别的窗口写） | 12-07 ～ 12-08 的 6 项都还没入稿；v5 原有开项照旧（`TODO[2c]` 等） |

## 3. 12-07 ～ 12-09 做了什么（本窗口；全部未提交）

| 事项 | 用户原话 | 结果 | 证据 |
|---|---|---|---|
| MACE 径向 MLP 按对计算 | "继续干"、"跑 fulda" | `pair_radial="index"`：径向 MLP 只算前一半边。5090 每步 1.903 → **1.785 ms（−6.2%）**，7 帧通过；2080 Ti −14%（冒烟级）。index 的 plan 结构与原版不同，不能装进同一进程 | `experiments/2026-12-07_mace_pair_radial/RESULTS.md` |
| 续跑两处修复 | "可以 我们横向接啥呢" | `resume_from` 先校验旧恢复点，再发布、清理、截断；校验失败时目录原样。`molink run` 用 `checkpoint_<step>.chk`，由 `state.json` 指名，续跑先核对步数。旧代码上两个 bug 都实际复现过；新回归 13 个 | `experiments/2026-12-07_resume_fixes/RESULTS.md` |
| 力模块准入 H2 | "可以做起来"（两次）、"好的 继续做"、"fulda 跑一下啊？" | 新声明类别 `force_provider`（ADR-008）；MOLINK 提供求值器，用真实 builder 建 Context 求值。`molink run` 和 `attach()` 在实例写了 `admission` 块时先核对登记：未登记或身份变了报 HI-PLG-007（点名变的字段），已退出报 HI-PLG-008。pair_mlp、DPA4 在 2080 Ti 和 5090 上都通过。FP32 容差按实测校准，每项余量 ≥ 100 倍；为满足余量升了两次版（v1 → v2 → v3），旧版保留。v3 下力约 4% 的整体误差卡在限上 | `experiments/2026-12-07_h2_force_admission/RESULTS.md`、`physics/hamiltonianir/docs/adr/ADR-008-force-provider-admission.md` |
| JAX 边容量溢出 | "继续补代码" | 模块新导出 `molink_jax_mlp_check_overflow`，runtime 在写输出行、写 checkpoint 之前调用。负对照：修复前，溢出在报告边界时会写出坏 checkpoint，溢出在最后一步时以 rc 0 静默完成；修复后都在提交前以 rc 1 停下。正常路径开销测不出（1.127–1.128 vs 1.126–1.130 ms/步） | `experiments/2026-12-08_jax_overflow/RESULTS.md` |
| KERNELCRAFT 二面角共享计算 | "然后 我们没啥事儿补一补代码" | 新模板 `kc_tpl_torsion_shared`（ABI 13）：PTP1B C2 计划里二面角求值 20 → 8 次，结果与 batch 逐位相同。2080 Ti kernel 实测：20 个成员慢 25%，192 个快 7%，1536 和 12288 个快 2.4–2.5 倍。所以**默认关闭**，计划与 ABI 12 相同。宿主层每步慢 20.7 µs，原因没查清 | `experiments/2026-12-08_kc_torsion_cse/RESULTS.md` |
| 整理 commit | "你先整理commit" | 6 个草稿，按序执行 | `.commit_drafts/2026-12-08_2245_*` |
| KERNELCRAFT 宿主边界（12-09） | "好了我们继续 。。。" | ABI 14：设备 box 改为 6 个数（OpenMM 约化三斜盒），正交盒结果与 ABI 13 逐位相同。真 OpenMM 对拍（初始、200 步后、改盒后）kasuga01 与 180 都 PASS。设备守卫标志放映射 pinned 内存：计划含越界下标时，新模块第 1 次评估后提交前检查就拦下、之后每次评估都报错；旧模块悄悄少算一项（−4.148 kJ/mol）。正常路径 +1.1 µs/步（180，64 原子最坏情形）；第一版每步 D2H 拷贝要多约 10 µs，已改掉 | `experiments/2026-12-09_kc_host_boundary/RESULTS.md` |

测试（12-08，kasuga01）：MOLINK `tests tests/observer tests/runtime` 265 passed（`JAX_PLATFORMS=cpu`）；HamiltonianIR 292 passed；KERNELCRAFT 359 passed、2 skipped（`KERNELCRAFT_LIB_DIR=build/kernelcraft-abi13`）；12-09 在 abi14 上 374 passed、2 skipped（`experiments/2026-12-09_kc_host_boundary/tests_abi14.txt`）。

新构建（都只编不改环境；旧目录都没动）：
- `build/kernelcraft-abi13/sm_{75,86,120}`、`build/kc_module-abi13`；
- `build/kernelcraft-abi14/sm_{75,86,120}`、`build/kc_module-abi14`（12-09）；
- `experiments/2026-12-08_jax_overflow/build/libmolink_jax_mlp.so`（kasuga01 用）；
- `experiments/2026-12-07_h2_force_admission/fulda/models/pair`（fulda sm_120 的 pair_mlp）。

## 4. 待用户定

1. **提交**：6 个草稿是否照做（`.commit_drafts/2026-12-08_2245_0_ORDER.md`）。第 1 个约 232 MB（3 个 `.pjrt`），草稿里附了不带 `.pjrt` 的替代命令。
2. **KERNELCRAFT 共享模板**：是否接进 cost model，按规模自动选。当前用到的规模（20 个 CV）用不上，不急。
3. **H2 能量度量**：是否把相对 |E| 的能量检查改成绝对值或按原子数归一（DPA4 这类模型现在偏松）。
4. **MACE 适配器**是否转进 `molink/jaxmlp/models/`；每步削减是否继续做第 2、3 项；径向 MLP 是否允许用 TF32（会降低精度）；要不要补 torch_cueq 对照臂（需要 fulda 上能快速 import cuequivariance_torch 的环境）。
5. **溢出检查的新模块库**：是否替换现有作业引用的旧库（fulda 需另编）。
6. **KERNELCRAFT ABI 14 模块（12-09）**：修复确认后写提交草稿；现有作业引用的 `kc_module-abi12` / `abi13` 是否换成 `kc_module-abi14`（换了之后三斜盒能跑、设备错误会报，正交盒结果逐位不变）；`PAPER_DRAFT_v5.md` 第 472 行"host seam 三斜盒、设备错误标志上报"是否改。

## 5. 机器与环境速记

- 冒烟默认在 kasuga01（181，2080 Ti）或 180；fulda（5090）做计时，启动前单独查负载。openmm-ES 窗口这两天在线，用 fulda 前后会互相告知。kasuga01 的 GPU 也常被别的窗口占用，计时要在结果里注明。
- fulda 经 NFS 读文件很慢（约 5 MB/s）；看进度要直接 ssh 过去读，NFS 视图有延迟。用 ssh 启动作业时，命令会挂到超时才返回，但作业其实已经起来了，按 `pids.txt` 核实。
- openmm-ES 的 `experiments/2026-11-22_ptp1b_cv/layer_C2.yaml` 已经不在（12-08 查）。PTP1B C2 的 20 个 CV 定义可用 `experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/cvs.json`。
- 环境（都按生产对待，只读）：`openmm_dev`、`openmm_8.6_dev`（KERNELCRAFT 测试用）、`openmm_dpa4c`（DPA4）、`openmm_dev_cueq`、180 的 `openmm_dev` 副本（fulda 挂载；里面没有 PJRT 插件）、fulda 的运行库本地副本。详见项目 `CLAUDE.md` 环境表。
- 仓库在 NFS 上，git 报 dubious ownership 时用 `git -c safe.directory=/home/ruigengji/molink`。

## 6. 2026-12-15（本窗口，未提交）
- 2026-12-16 下午：用户转来复核意见，说“同意吧 继续往下干 我负责 之后的 git问题”。①续跑漏洞已修：事件调度写进运行身份，改了调度就拒绝续跑；②SegmentRunner 已接入事件调度（`schedule=`），SidecarRunner 没接；MOLINK 301 passed（`experiments/2026-12-16_schedule_protocol/RESULTS.md`）。③P3.1 / P3.2 已做：MOLINKForce 的共享缓冲与依赖图（构建 `df-20261216T140326`），以及 `module_graph` 入口；180 验收 53 PASS，C++ 回归与旧构建相同（`experiments/2026-12-16_module_dataflow/RESULTS.md`）。顺带发现 OpenMM 8.5.2 的 XML 读取对以 `&quot;}` 结尾的属性有 bug。④P3.3 已做：`setConcurrentModules(true)` 让每个模块在自己的 stream 上执行，按依赖图用 event 同步，结果与单 stream 逐位相同；构建 `df-20261216T142058`，180 验收 66 PASS（同一份 RESULTS §2b）。⑤P4 的一项已做（用户：“然后继续往下做 吧。。。”）：edge_builder 生产边表，jax_mlp 新增 `shared_edges` 形式，多个模型共用一份边表；180 验收 ALL PASS，冒烟计时两个模型每步 −28%，开并发 −38%（`experiments/2026-12-16_shared_edges/RESULTS.md`；jax_mlp 新构建在 `build/jax_mlp-20261216df`，已登记的那份没动）。⑥复核（用户贴来）指出 3 个问题，已修并做完第一批 P3.6–P3.10：共享缓冲语义契约（插件比对，生产者 cutoff 0.4 / 模型 0.5 时拒绝建 Context）、module_graph 入口补齐（assert 副作用、concurrent_modules、邻居表、自动登记提交前检查），并修了 config 经 XML 存读后不报错地损坏（OpenMM 读取 bug，在序列化里绕开）。180 验收 ALL PASS，MOLINK 317 passed（`experiments/2026-12-16_shared_edges/RESULTS.md` §5）；插件 `df-20261216T152533`。⑦fulda 作业已完成（16:25–16:33，exit=0；用户：“你做一下  fulda 空的就测”）：DPA4、MACE 已接入共享边表（P4.4）。四个模型对在 5090 上的正确性都在同一模型自身波动的 2 倍以内；收益拆分：重模型上共享边只省 1–2.5%，主要收益来自并发；轻模型加大体系（pair_mlp 2448 原子、40 万候选对）时，共享边省 0.22 ms/步（`experiments/2026-12-16_shared_edges/RESULTS.md` §6）。补测各自挑边 + 并发（X2c，16:50–16:55，用户：“开干”）：并发的收益与共享无关；开并发后 DPA4 / MACE 上共享不再有收益（X2c ≈ Y2c），pair_mlp 2448 原子时开并发后共享仍省 0.34 ms/步（−26%）（同一份文档 §7）。P4.1 / P4.3 跨模块梯度传播已做（用户：“开干”）：edge_builder 写边向量，模型只对边向量求导，反向用定点加法汇总成力；180 验收 ALL PASS，开并发前后力逐位相同；5090 上 pair_mlp 2448 原子两个模型开并发 0.677 ms/步，各自筛边为 1.315（−49%），只共享边表为 0.989（同一份文档 §8）。MOLINK 318 passed。DPA4 / MACE 边向量路径已做（用户 2026-12-16：“开干 fulda 拿着”）：fulda 5090 上 vcheck ALL PASS；两个模型开并发时 DPA4 9.616 → 9.474 ms/步（−1.5%），MACE 3.415 → 3.305（−3.2%）；单模型 −1.5% / −5.1%（RESULTS §8.1）。下一步候选：P4.2 共享径向基（预计收益比边向量更小）；第三批：自动决定共享还是各自算、串行还是并发。

**P2.1–P2.5（KERNELCRAFT 编译器层，用户 2026-12-16：“开干”“继续干干完”）已做**，结果与边界见 `experiments/2026-12-16_kc_p2/RESULTS.md`。构建 `build/kernelcraft-abi16/sm_{75,120}`、`build/kc_module-abi16`；KERNELCRAFT 468 passed、MOLINK 318 passed；真 OpenMM 两台 ALL PASS。下一步候选：组 CV 计算量的 microbench（让 cost model 的绝对预测可用）；`cv_torsion_table_bias` 进 cv_group；现有作业是否换 ABI 16 模块（选项默认关，换了计划不变）。
