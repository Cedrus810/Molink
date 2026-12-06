# MOLINK 项目状态（STATE）— 2026-12-05

> 用户原话（2026-12-05）："写state"。本文件一页总览项目到哪了。施工细节与证据以最新交接 [`HANDOFF_2026-12-04.md`](HANDOFF_2026-12-04.md) 和 [`INDEX.md`](INDEX.md) 为准；与用户最新原话冲突时以原话为准。
> 接手阅读顺序：项目根 `CLAUDE.md`（环境表、硬规矩）→ 本文件 → `HANDOFF_2026-12-04.md` 的"必读"。`docs/archive/` 已封存，不读。
> 状态标记：✅ 完成　🟡 部分完成　❌ 未开始　⏳ 已写、待用户确认
> 本窗口（molink-49，kasuga）这两天只做了路线 B（cuEquivariance）。其余各行按文档写，标【未核实】的只对过源码修改时间，没有复跑。

## 0. 重要

- **运行 cuEquivariance 模型必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**，写在运行脚本里，不写进代码（用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。这是 cue 0.10.0 未公开的变量，升级 cue、换模型或换架构后要重新验证（`experiments/2026-12-04_cueq_cache/RESULTS.md`）。
- **fulda 跑 cueq 要用本地盘副本** `/home/cyanus/molink_rt/`（openmm_dev_cueq 的 6 个运行库，按生产对待），环境设置照 `experiments/2026-12-04_cueq_cache/fulda_local.sh`。给 fulda 的二进制要用 conda 编译器编（kasuga01 系统 g++ 产物要求 AVX-512，fulda 跑不了）。
- **路线 B 的正式路径代码未提交**（8 个文件，见 §3），`.commit_drafts/` 还没写，等用户确认。全程没跑 git。

## 1. 一句话

三层底座（MOLINK runtime / KERNELCRAFT / HamiltonianIR）与 JAX 力模块底座都已可用。路线 B 把 cuEquivariance 接进了 OpenMM 进程内：MACE-OFF24 medium 在 5090 上 1.914 ms/步，比纯 JAX 快 3.4 倍，比 openmm-ml + mace-torch 快 14 倍，首次启动 10–17 s。12 月 3 日清单里的续跑修复、KERNELCRAFT 二面角共享计算、HamiltonianIR 力模块准入都还没做。

## 2. 各部分状态

| 部分 | 状态 | 已有 | 剩余（出处） |
|---|---|---|---|
| **MOLINK 通用 runtime** | 🟡 | R1/R2/R4：段循环、联合 checkpoint、`molink run`；C1–C3 二进制帧与 `tables_<step>.npz` 已合入；openmm-ES 生产作业已调用共享 runtime | ❌ `resume_from` 回退失败（先删新快照再读旧表）；❌ `molink run` 的 force_provider 中断时 checkpoint 与步数错配。两者源码自 11-27 / 11-19 未改【未核实】（`PLAN_2026-12-03` §1）。R5 收尾（转发层清理、双后端回归）在 openmm-ES 侧【未核实】 |
| **MOLINKForce / abi.module** | ✅ | 多模块 `addModule`、邻居表共享、异步执行（`setAsyncExecution`）、primary-context shim | B6 表分段更新：独立构建已测，完整作业成本待测（`PLAN_2026-12-03` §5）【未核实】 |
| **KERNELCRAFT** | 🟡 | V0、V1 完成；宿主内 `abi.module` 力区域、融合发射、三方选择；二面角与 sin/cos 算子（ABI 12）；DHFR / PTP1B 对拍与计时 | ❌ 二面角 CSE lowering（目前 CSE 结果只写进 `explain`）；❌ 实际作业接入可更新表偏置；❌ 三斜盒、设备端错误回传。相关源码自 11-22/23 未改【未核实】（`PLAN_2026-12-03` §2） |
| **HamiltonianIR** | 🟡 | observer 准入（H1）闭环：登记、运行、退出、退出后拒跑；244 测试 | ❌ 力模块准入 H2（`molink/observer/admission.py`、`molink/forces/__init__.py` 自 11-18/19 未改）【未核实】（`PLAN_2026-12-03` §3） |
| **JAX 力模块底座** | ✅ | `molink.jaxmlp` 导出、`jax_mlp` 模块、`JaxForce`；pair_mlp、DPA4（5090 压实版 5.12 ms/步）；A 组合示例（JAX 势 + KERNELCRAFT bias 同 Context） | 边容量溢出时，报错前一两步的输出与 checkpoint 可能已被提交（`PLAN_2026-12-03` §4）；A3 判据、A4 融合净开销【未核实】 |
| **路线 B：cuEquivariance** | ✅ B0–B3 | 见 §3 | 每步削减（§3）；torch_cueq 对照臂；MACE 适配器转正；多卡（用户："这个真的测不了"） |
| **论文** | 🟡 | `PAPER_DRAFT_v4.md`（2026-11-26） | TODO[2c] KERNELCRAFT 完整采样作业三臂对照；路线 B 结果尚未入稿 |

## 3. 路线 B（本窗口，2026-12-03 ～ 12-04）

| 步 | 状态 | 结果 | 证据 |
|---|---|---|---|
| B1–B2-4 探针（他人补）与验收 | ✅ | 数字与代码、证据一致；发现 4 处问题（边表写死、plan 固定 0 号卡、未去重同名库、重复注册） | `experiments/2026-12-03_cueq_probe/RESULTS.md` |
| B2-2 导出器 / B2-5 正式路径 | ✅ ⏳ | 4 处问题已修；探针模型在 OpenMM 内 7 帧通过；pair_mlp、DPA4 导出逐字节不变，运行期回归通过；CPU 测试 24 passed | 同上 |
| 补测 | ✅ | plan 结构不同的两个模型同进程时，第二个报错拒绝、第一个不受影响；库来源不影响结果；能量噪声 1–2 个 FP32 ulp，判据改用实测值（用户："设置的 上线太小了"） | 同上"补测" |
| B3 MACE-OFF24 medium | ✅ | JAX + cue 重写，FP64 与 mace torch 逐层一致；5090 A4：**cueq 1.914 / 纯 JAX 6.575 / openmm-ml + mace-torch 26.80 ms/步**；三臂正确性通过（torch 臂能量 cubic 帧超限约 4 ulp，是 mace-torch 自身舍入） | `experiments/2026-12-03_mace_jax/`、`2026-12-04_mace_fulda/` |
| 首次启动 | ✅ | 5090 原来 79–556 s → 10–17 s（`U1D_ALGOS=4` + fulda 本地盘副本）；NVRTC 缓存不能用，并行编译没有收益 | `experiments/2026-12-04_cueq_cache/` |
| 每步削减 | ❌ | 5090 每步 1.82 ms GPU 时间：cue 卷积 0.80、逐边径向 MLP 等 0.56、节点线性层 0.28、其他 0.18。可砍：径向 MLP 两个方向重复算（约 0.25 ms）、约 20% 边槽位是空槽（0.15–0.2 ms）、skip_tp 多算 9 种元素（约 0.1 ms）；以上都是估算 | `2026-12-04_mace_fulda/RESULTS.md`"每步时间构成与可砍项" |

**未提交的正式文件**：`molink/jaxmlp/export.py`、`molink/jaxmlp/cueq.py`（新）、`molink/jaxmlp/force.py`、`sdk/examples/jax_probe/cueq_loader.h`（新）、`pjrt_util.h`、`jaxc.cpp`、`sdk/modules/jax_mlp/jax_mlp_module.cpp`、`tests/test_jaxmlp_cueq.py`（新）。MACE 适配器只在实验目录（`experiments/2026-12-03_mace_jax/mace_cueq.py`、`extract_mace.py`）。

## 4. 待用户定

1. 路线 B 正式代码是否确认（确认后写 `.commit_drafts/`）。
2. MACE 适配器是否转进 `molink/jaxmlp/models/`。
3. 下一步做哪项：路线 B 的每步削减（建议先做"径向 MLP 按对计算"，数学上等价、最容易验证），还是 12 月 3 日清单的续跑修复 / KERNELCRAFT CSE / H2。
4. 径向 MLP 是否允许用 TF32（会降低数值精度）。
5. 要不要补 torch_cueq 对照臂（需要能在 fulda 上快速 import cuequivariance_torch 的环境）。

## 5. 机器与环境速记

- 冒烟默认在 kasuga01（181，2080 Ti）或 180；fulda（5090）做计时，启动前单独查负载，也给别的窗口用。openmm-ES 窗口这两天不在线。
- fulda 经 NFS 读文件很慢（约 5 MB/s）；看进度要直接 ssh 过去读，NFS 视图有延迟。
- 环境（都按生产对待，只读）：`openmm_dev`、`openmm_8.6_dev`、`openmm_dpa4c`、`openmm_dev_cueq`、180 的 `openmm_dev` 副本、fulda 的运行库本地副本。详见项目 `CLAUDE.md` 环境表。
