# KERNELCRAFT 编译器层 P2.1–P2.5（2026-12-16）

用户 2026-12-16 对底座 TODO P2.1–P2.5 说“开干”，中途说“好了我要下班 你收尾”，之后又说“继续干干完”。

## 改动

改前的文件都备份成 `*.bak_20261216d`。

| 项 | 做了什么 | 代码 |
|---|---|---|
| P2.1 通用 CSE | 新 kernel `k_cv_group`（op 23，ABI 16）：一次发射里算 U 个唯一 CV 节点和 K 个偏置消费者。同一 CV 只算一次，各消费者的 −dU/ds 累加到节点上，每个节点只施力一次。九种 CV 都覆盖（二面角、距离、角度、RMSD、配位数、路径、组心距离、回转半径）。RMSD 节点有 √MSD 和 MSD 两个输出，路径节点有 s 和 z 两个输出，所以 `squared` 不同的两个 RMSD 偏置、同一组帧上的 path_s 与 path_z 都只算一次。消费者有四种：1–3 轴样条表（每次发射至多 4 张表）、harmonic / 上墙 / 下墙、二面角模板偏置（`cv_torsion_bias`）。节点按语义参数逐字段去重，不用 hash。共享项报告也覆盖了这一族 | `table_bias.cu`、`lowering/templates.py`（`cv_nodes_of`、`pack_cv_group`）、`runtime/executor.py`、`analysis/fusion.py`（cvgroup 候选）、`analysis/cse.py` |
| P2.3 共享计算进划分 | ① 二面角共享模板放进划分搜索：划分单位改成“同一个二面角的全部成员”，共享模板作为子组选项。原来是划分完之后才对整组二选一。② cvgroup 的“分组 / 逐个发射”由 cost model 决定。③ 与组内共用二面角的 `cv_torsion_bias`，比较“并入 cvgroup”和“留在二面角组”两种整体配置的总预测，取小的 | `analysis/cost.py`（`select(torsion_share=)`、`_torsion_partition`、`_cvgroup_cost`） |
| P2.2 显存复用 | 力区域计划里的中间缓冲（scratch 父槽）按存活区间打包进一块 arena：被打包的槽改成 arena 的视图，C 侧不用改。导出时用 `verify_scratch_arena` 独立复核 | `runtime/force_region.py`（`pack_scratch_arena`） |
| P2.4 多架构标定 | 新 microbench kind 11（cv_group）和 12（单个 cv_bias），kernel_info 加 id 11 / 12。哪些标定项要重测，从“缺 tsh 就重标”的特判改成通用判断：库能标定、缓存里却没有的 kernel 都重标（`missing_kernels`）；`calibrate` 里库不支持的 kind 一律跳过 | `templates.cu`、`analysis/calib_cache.py`、`analysis/cost.py` |
| P2.5 计划缓存 | `cached_export`：缓存键包括 spec、导出选项、refs、引用文件的字节数与 mtime、编译器源码的字节数与 mtime、ABI 版本。读缓存时逐字段比对，任一项不同就重新导出，日志写明是哪些字段；坏文件也是重新导出 | `runtime/force_region.py` |
| 入口 | `kernelcraft_region` 新增实例键 `cse`、`memory`、`plan_cache`，三个都默认关闭。另修了 `assert f.addTable(...)`：它把建表放在 assert 里，PYTHONOPTIMIZE 下会被跳过，表就没建 | `molink/forces/entries/kernelcraft_region.py` |

- 三个新选项都默认关闭：`export(cse=False, memory=None)`。不开时计划与之前相同，有测试核对（`test_default_plan_unchanged`）。
- 构建产物：`build/kernelcraft-abi16/sm_{75,120}`、`build/kc_module-abi16`。
- 第一次 OpenMM 运行时，模块报“plan uses op 23, which this module build does not know”：`kc_op_supported` 的上限还停在 op 22。改到 op 23 并重编之后通过。

## 测试

- KERNELCRAFT：**468 passed**、2 skipped（`tests_kc.txt`）。新增 3 个测试文件：
  - `test_cv_group.py`（9 个）；
  - `test_region_arena.py`（4 个）；
  - `test_plan_cache.py`（2 个）。
- `test_cost_identity.py::test_calibration_sane` 原来要求所有标定过的 kernel 都不用栈内存（local 0）。cvg / cvb 是单 block 的 CV kernel，本身就带栈帧（局部数组、exp / log / sincos），分组和不分组两个选项都是这类 kernel，所以给这两个放宽了。
- MOLINK：**318 passed**（`tests_molink.txt`）。

## 真 OpenMM 端到端（`e2e.py`、`run_e2e.sh`）

同一个 System 里挂两个 `kernelcraft_region`，都走 CUDA mixed：
- A：不分组；
- B：`cse` + `memory: arena` + `plan_cache`。

算子是八种 CV 各两个以上消费者，外加一张 2D 表，共 18 个算子、8 个唯一节点。判据：能量相对 1e-10，力 1e-6·max|F|（float32 输出）。

| 机器 | 初态 | 换表后 | 200 步后 | 缓存第二次命中 | A ms/步 | B ms/步 |
|---|---|---|---|---|---|---|
| kasuga01 2080 Ti（`k01_20261216T233442`） | dE 0、dF 0 | 0 / 0 | 0 / 0 | 是 | 7.98 | **3.68** |
| fulda 5090（`fulda_20261216T233442`） | 0 / 0 | 0 / 0 | 0 / 0 | 是 | 6.14 | **2.80** |

- 两台都 ALL PASS。
- 能量和力逐位相同：每个消费者的能量是同一式子作用在同一个 CV 值上，能量分量按算子表序求和，顺序没变；力在 double 里累加的次序虽然不同，但输出成 float32 后没有差别。
- 计时：每步只有这 18 个算子，5 轮交替取中位数。各轮之间相差不到 0.3 ms。

## 标定与选择（`calib_check.py`、`run_calib.sh`）

两台机器都是第一次标定，因为 ABI 16 是新的身份字段：2080 Ti 用时 1.4 s，5090 用时 0.7 s。缓存写在 `build/kernelcraft-calib/`。

| 机器 | cost model 预测：分组 / 逐个发射 | auto 的选择 | KERNELCRAFT 实测：分组 / 逐个发射 |
|---|---|---|---|
| 2080 Ti | 37.2 / 164.8 µs | cv_group | 3923 / 8542 µs |
| 5090 | 25.8 / 114.5 µs | cv_group | 2957 / 6457 µs |

- 两台机器上 auto 都选中了实测更快的那个计划（分组约快 2.2 倍）。
- **绝对预测差了约两个数量级。** 原因：组 CV（RMSD、路径、配位数等）的计算量没有单独标定，cost model 把每次组 CV 求值按“一次 cv_bias 发射”计。这个例子里时间几乎全花在组 CV 上，单 block 串行算，每次求值要几毫秒。所以现在的 cost model 只能拿来比较“分组 / 不分组”，不能拿来预测时间。
- cvg 检验点误差：2080 Ti ≤ 6.4%；5090 在 512 这个点误差 46.5%，原因是 256 到 1024 之间只有两个拟合点，分段线性插值不准；其余点 ≤ 0.7%。

## 没做 / 边界

- 组 CV 的计算量没有标定（见上）。要准确预测，得按组大小、帧数等给每种组 CV 加 microbench。
- `cv_torsion_table_bias` 不进 cv_group：它有自己的 kernel，没有核对过系数布局和 cv_table_bias 的二面角轴是否完全相同。
- 用户写的 YAML 里 `cse` 的语义：`True` 不跑 cost model，按合法性分组；`"auto"` 要有 cost_consts。入口 `kernelcraft_region` 不跑标定，所以写 `"auto"` 时和 `true` 一样。
- P2.2 在这个例子里省得很少：不分组时 12800 → 1184 字节，分组时 4608 → 4384 字节。中间缓冲本来就小。它的价值在于少一些 cudaMalloc，以及大组 CV 的工作区可以复用。
- 宿主层每步的开销没有单独拆出来。
