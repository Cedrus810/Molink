# M-D 第二段：代码基础 施工计划（2026-11-22，kasuga 窗口）

> **状态（2026-11-22）**：用户对"按这个计划从 D1 开工吗？"答"可以"。**D1–D6 已做，冒烟通过（180 2080 Ti；D6 另在 181）**，结果与证据
> `experiments/2026-11-22_md2_foundation/RESULTS.md`。备选后端的 OpenMM 实测入口已接上（RESULTS §6，用户 2026-11-22"可以"）。D4 的实测验证在 180 上做（用户 2026-11-22："啊验证对错是 180 不是fulda啊"、"那就直接做"）。

上位设计：`docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` §4 第二段、§8（任意新 CV 怎么接入、怎么判定）；RFC `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` §1.2（效应模型）、§2（pass 序列里的 Canonicalization / CSE）、§3.1 F2、§6.3、V3（Plugin Capability Contract）。

## 0. 用户原话

- 2026-11-22："可以了 你在可以开始做md-2段代码基础"
- 2026-11-20（§8 的来由）："我们 是不是 需要加一个 fuse 不 fuse 的 判据？ 还是说 如果 cv自己本身过于复杂时候也可以fuse"；"主要是 任意加进来怎么判定"；"信息不够实在不行 加一个 自己的 benchmark 环节 然后告诉你（嗯）"

**与你说的可能不同**：我把"代码基础"理解为**和具体 CV 无关的那部分**，也就是 §8 列的 4 个缺口加上 CSE，**不做任何 openmm-ES 的具体 CV 算子**。原因是 openmm-ES 窗口 11-22 请我们等 PTP1B 的 CV 清单（1120-03）定了再选算子（INDEX §6.2）。

## 1. 现状（2026-11-22 读代码核实）

- 加一种算子现在要改 8 个文件，每个文件都按类型名写死：`api/operators_registry.py`（效应、参数）、`analysis/fusion.py`（`FUSIBLE_BATCH_TYPES`、`GLOBAL_BOUNDARY_TYPES`）、`analysis/cost.py`（`_options` 按类型分支）、`runtime/force_region.py`（`_UNFUSED_DBL` / `_FUSED_DBL`：哪些参数能绑全局参数）、`runtime/executor.py`、`lowering/{templates,memory}.py`、`backends/cuda/binding_table.py`、`frontends/validate.py`。
- 效应已经是注册表必填（用户 spec 写不了效应，写错 KC-P115），但"能不能 batch 融合"、"是不是全局归约边界"、"成本怎么算"不在注册表里，而是散在 fusion / cost 里。
- 没有 CSE：同一对原子的距离、同一组的中心，在不同算子里各算一次。
- 成本模型只比较 KERNELCRAFT 内部的方案（unfused / batch / block），**没有** KERNELCRAFT 路径的固定开销（第一段实测，2 个 CV 时约 10 µs/步，DHFR，5090），也**没有**"不走 KERNELCRAFT"（OpenMM 原生或 CV 自己的模块）这个选项。
- 标定（`cost.calibrate`）要手动调用；没有"信息不够就自己跑一段 benchmark"。

## 2. 施工步骤

每步做完先冒烟（180，2080 Ti，KERNELCRAFT ABI 11 库 `build/kernelcraft-abi11/sm_75`），再进下一步。

| 步 | 内容 | 验收 | 机器 |
|---|---|---|---|
| D1 | **算子描述符统一入口**：注册表每项补齐 §8 第 1 层要的字段：能否 batch、是否全局归约边界、可绑全局参数的参数及其 dbls 位置、成本钩子（用哪几个标定 kernel、w 怎么算）、oracle。fusion / cost / force_region 改为读注册表，不再写类型名。加 `register_operator(desc)`，进门先校验字段齐全 | **不改行为**：KERNELCRAFT 现有测试全过；golden IR 逐字节相同；`force_region.export` 对第一段的 spec（fused / unfused）导出的计划逐字节相同 | 181（纯 Python）+ 180（GPU 测试） |
| D2 | **黑盒算子**（RFC §1.2）：注册时缺效应声明，或声明为 `opaque`，就当同步边界处理：不进任何融合组，单独发射，计划解释里写明"未声明效应，没有参与融合" | 负向测试：opaque 算子与可融合算子相邻时，融合组不跨过它；计划解释里有这一条 | 181 |
| D3 | **CSE 分析 + 计划报告**：算子声明自己要用的"共享项"（规范键，例如 (i, j, pbc) 的距离、(原子集合, 权重, pbc) 的组中心）；新 pass 放在 DAG 之后、融合之前，统计每类共享项的请求数 / 唯一数和依赖，写进计划解释。格式对齐 openmm-ES CVGraph 计划报告（`design_cvgraph.md` §2.4：请求数 / 唯一数 / 依赖）。**这一步只做识别和报告，kernel 里真正共用计算放到具体算子那一步做** | 人工构造的 spec（重复 pair、重复组）计数与手算一致；没有重复时报告为空、计划不变 | 181 |
| D4 | **成本模型补两项**：① KERNELCRAFT 路径固定开销（新 microbench：空力区域计划经 `kc_exec_forces` 跑一遍，加上转换 kernel）；② 备选后端成本：由调用方传入（数字或计时回调），作为第三个选项"不走 KERNELCRAFT"参与比较。计划解释给出三种方案的预测值和选择理由 | 用第一段的实测数复核：2 个 CV 时选"不走 KERNELCRAFT"、32 个 CV 时选融合（与 `experiments/2026-11-20_md_force_region/RESULTS.md` 第 3 步的实测方向一致） | 180（用户 2026-11-22："啊验证对错是 180 不是fulda啊"；原写"数字结论只在 5090"，已按用户改） |
| D5 | **信息不够就自己跑 benchmark 并报告**（用户 11-20 原话）："信息不够"指算子没有标定点，或几个方案预测值的差小于标定误差（误差取 `calibrate` 里检验点的实测相对误差）。这时用 `force_region.run` 在当前 GPU 上把几个候选计划各短跑一段计时，按实测选；实测数和选择写进计划解释，并由 `libkernelcraft_module.so` 在 create 日志里打印。不会悄悄退回 | 构造一个没有标定的算子组合，触发自跑，计划解释里有实测数和选择；有标定且差距明显时不触发 | 180 |
| D6 | **自动标定和缓存**：首次使用时自动跑 `calibrate`，结果按 GPU 名、SM 数、驱动版本、KERNELCRAFT ABI 版本存成常数表文件，之后直接读。**不用 hash 判断缓存**（全局规则）：这几个字段逐个比对，有一个不同就重新标定，并在日志里说明原因 | 换一台机器（180 → fulda）自动重标；同机第二次直接读表 | 180、fulda |

D1 → D2 → D3 互相独立程度低，按顺序做；D4 依赖 D1；D5 依赖 D4；D6 可以和 D5 并行。

## 3. 不做

- openmm-ES 的具体 CV 算子（coordination、hydration、q6、PATHMSD、combine…）：等 PTP1B 的 CV 清单（1120-03）。
- kernel 里真正共用计算（CSE 的 lowering）：跟第一个具体算子一起做。
- 改 `abi.h`、MOLINKForce、插件；改 KERNELCRAFT 已有的 C ABI 函数（只增不改）。
- 新增会拦运行的门（全局规则 §8）。D1 的"进门校验"只拦注册时字段不全的算子描述符，不拦运行。

## 4. 风险

- D1 是重构：要保证"不改行为"，靠 golden IR 和计划逐字节对比；不逐字节相同就停下查，不改判据。
- D4 的固定开销 microbench 测的是 KERNELCRAFT 自己发射的部分；abi.module 的 gather / scatter（M-B 实测约 3–4 µs/步）在 KERNELCRAFT 之外，只能当常数传入。
- D5 的自跑 benchmark 要占 GPU 时间：每个候选限时（默认几百毫秒），总时间写进计划解释。

## 未确认（Claude 推断）

- 第一段 2 个 CV 时约 10 µs 的固定开销，由十来个小 GPU 操作组成：按已有单项数字推算，没单独拆（11-20 交接"未确认"一节）。D4 的 microbench 会给出实测。
