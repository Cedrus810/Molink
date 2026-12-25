# MOLINK 项目状态（STATE）— 2026-12-24

> 只写当前在哪、下一步、指针。做完的事看 [施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md) 和 [索引](INDEX.md)，数据看各实验目录的 RESULTS.md。
> 带引号的"用户"是原话；其余都是本窗口写的，与用户原话冲突时以原话为准。

## 1. 当前在哪

- 底座 P0–P6.3 已做（P3.4、P4.2 没做，P3.5 建议不做）；P8、P9、P11–P14 第一步验收通过；P10 多 GPU 不做（用户 12-23："我没 多 gpu。。。"）。
- 12-23 下午到晚上新写的，单元测试都通过（host-b / 181，日志 `experiments/2026-12-23_round_fulda/unit/`；HamiltonianIR 305 在 181），**GPU 验收见下**：

| 项 | 内容 | GPU |
|---|---|---|
| P9 | 模块的每粒子参数和表、`molink sdk new --kind particles` | 2080 Ti 过 |
| P13 | 按批算的稀疏近邻、`MixedBatch(reserve=…)` 换组成不重编 | 2080 Ti 过 |
| P15 | 共享缓冲的 GPU 统计 `buffer_stats`，已接进 compose 和 `molink run` | 2080 Ti 过 |
| P16 | 几个区域共用边表、重叠区域的容斥权重 | 2080 Ti 过（修了一处读错边） |
| P17 | MM → ML/MM 自由能：`switch_region_mm`、`molink fe` | TYK2 两条腿跑完，溶液腿没收敛，见 §2；窗口可以用多时间步（见 P20） |
| P18 | 链接原子（蛋白残基进 ML 区域） | 2080 Ti 过：二肽侧链甲基，TYK2 的整个残基（两处、三处切键；`experiments/2026-12-24_residue/RESULTS.md`）；切断处没对照 QM |
| P20 | 多时间步 `molink/mts.py`、`subtract_region_mm`；12-24 下午接进 `molink run`（组合配置的 `mts`） | 5090：TYK2 隔 2 步快 20%，隔 3 步发散；`molink run` 接入在 2080 Ti 过（`experiments/2026-12-24_mts_run/RESULTS.md`）；1 ns NVE 两个起点稳定，漂移比常规 ML/MM 大 14–17%（3090）；与 λ 一起用（`molink fe` 的窗口）2080 Ti 过（`experiments/2026-12-24_mts_lambda/RESULTS.md`）；恒压 100 ps 与常规 ML/MM 一致，4080 上快 44%（`experiments/2026-12-25_mts_npt/RESULTS.md`） |
| P22 | 二阶导数 `molink/jaxmlp/hessian.py`、`molink/forces/hessian.py`（12-24 傍晚，CPU 单元测试过） | pair_mlp、MACE 的 ML/MM 接真实插件过（181，jax 求导在 CPU）；jax 在 4080 上成批算每个方向 0.63 ms |

- 构建：插件、edge_builder、buffer_stats 用 `20261223d`，**jax_mlp 用 `20261224a`**（修了几个区域不共享边表时读错边）。结果和原因见 `experiments/2026-12-23_regions_stats/RESULTS.md`。
- **12-22 到 12-25 的改动已整理为干净提交**（历史见 `git log`）。

## 2. 下一步

1. 新构建的全量回归已过（[结果](../experiments/2026-12-24_regression/RESULTS.md)）。
2. 以后的全量回归：`experiments/2026-12-24_regression/regress.sh`（181，用户同意后；committee_heavy 单独占一张卡）。**host-b 上永远不跑回归**，用户 12-23："host-b 永远不要跑回归 就要1 测试 2 测速"。
3. TYK2 自由能：12-25 跑完，结合态可用，**溶液腿没收敛**（中间窗口的 dU/dλ 突跳约 15 kJ/mol），不给结合态 − 溶液的差。用户 12-25："跑完了就跑完了 停止就好"，不加长，等用户说。[结果](../experiments/2026-12-23_tyk2_fe/RESULTS.md)
4. 通知 openmm-ES：`molink/runtime/` 改过 SidecarRunner 的事件调度和 SegmentRunner 的 `timings.json`；打算让 SegmentRunner 的恢复点存模块内部状态，对方同意后再改。
5. 轮次顺序见 [NEXT_STEPS_2026-12-24.md](NEXT_STEPS_2026-12-24.md)。P20 的 1 ns NVE 对照已完成（3090，两个起点，稳定），恒压与正式测速 12-25 做完。P22 的 GPU 测速也做完了（host-c，作业 41887），脚本 `experiments/2026-12-25_yayoi42/job_yayoi42.zsh`，结果在同目录 `out/`。P18 做完。开发可接：P19、P21、P23（见[施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)）。P13 的 MM 按批建议不做。
6. ML/MM：2 fs 下 1 ns 漂移与纯 MM 看不出差别（同一份结果）；NPT 没做。

等条件的：

- cuPotential：等用户的 8.5 版（[索引](INDEX.md) §6.1）。用户 12-22："你可以 借用参考。。。 然后呢。。。 我之后写一个 8.5 的 版本 你不要着急。。。 然后呢？"
- host-b 上测按批算（要 cueq 环境）：环境在 NFS，冷读近 4 分钟没启动。要不要在 host-b 本地放一份，由用户定。

定了的：**不接 mace-jax**。用户 12-24："因为mace 整个架构在大重构。。。） 不想接"。我们的 MACE 是自己写的前向（`molink/jaxmlp/models/mace.py`）加提取好的权重，不依赖它。用户同日说"我们 jax 都要拆了"，随后说"未来再说 整个 mace项目他们： mace2.0 锐意开发中"：MACE 相关的改写（包括去掉 `cuequivariance_jax`、写原生 CUDA 版）先不做，现有的 MACE-OFF24 导出物照用。

**fast_macepolar**（`<home>/fast_macepolar`，MACE-POLAR-1 的手写 CUDA 推理，别的窗口在做）：用户 12-24："他没干完 所以等干完了 和你们这边接过来"。在它做完、用户说接之前不动、不读它的代码；MOLINK 这边不另写 MACE 的 CUDA 版。

没定的问题（本窗口列的）：现有作业换不换新构建；路线 B 还削不削每步耗时、径向 MLP 用不用 TF32。

论文：当前稿 `PAPER_DRAFT_v6.md`（12-24）。还缺正文引用文献、三张示意图；收尾顺序在稿子的工作台账里。

## 3. 现用构建

| 产物 | 新（用这套；2080 Ti 全量回归过） | 上一套（2080 Ti 全量回归过） |
|---|---|---|
| MOLINKForce 插件 | `projects/openmm-kokkos/build/df-20261223d` | `projects/openmm-kokkos/build/df-20261223c` |
| jax_mlp | `build/jax_mlp-20261224a` | `build/jax_mlp-20261223b` |
| edge_builder | `build/edge_builder-20261223d` | `build/edge_builder-20261222r` |
| buffer_stats | `build/buffer_stats-20261223d` | 无 |
| KERNELCRAFT | `build/kernelcraft-20261222j/sm_{75,86,89,120}`、`build/kc_module-20261222j` | 同左 |

- 5090 上全量回归过的是更早的 `df-20261222r` + `jax_mlp-20261222v` + `edge_builder-20261222r`。
- 新的多了 `replaceModule`、参数导数、模块身份与内部状态。已登记准入的 jax_mlp 仍是 `build/jax_mlp-20261216`。
- 跑 GPU 脚本：`JAX_MLP_TAG=20261224a bash experiments/2026-12-22_reduction/run_gpu.sh 20261223d 20261223d <脚本>`，四台通用。不给 `JAX_MLP_TAG` 时用的是 `20261222v`。脚本里写死了旧插件 tag 时用环境变量 `PLUGIN_TAG` 覆盖，edge_builder 用 `EDGE_BUILDER_TAG`。
- 要 jax 用 GPU 的脚本（按批求值）：例子 `experiments/2026-12-23_lifecycle/run_gpu.sh`。

## 4. 坑

环境与机器：

- `openmm_dev` 里的 jax 只能用 CPU（0.10.2 对 CUDA 插件 0.11.1）；`molink.jaxmlp.batch` 要用 GPU 时在 `openmm_dev_cueq` 里跑，NFS 冷启动约 2 分钟。
- 单元测试放 180 跑：那里有本地盘的 `openmm_dev` 副本，NFS 慢时 181 上 2 分钟连 import 都做不完。脚本 `experiments/2026-12-24_mts_lambda/unit_all.sh`。
- `molink run` 往 NFS 写得很勤时以前慢 5 倍（TYK2 上 2.5 ms/步，写本地盘 0.51）；12-25 改成每个输出文件整段只打开一次（`molink/rows.py`），写一行快约 60 倍，真实作业还没重测。NFS 堵死时窗口启动、checkpoint 照样会卡，长作业仍建议放本地盘，例子 `experiments/2026-12-23_tyk2_fe/{stage,all_local}.sh`。
- 启动 GPU 作业前单独查一次占用，不和启动写在同一条命令里；测速跑完再查一次有没有重叠。
- host-b 的 `openmm_dev` 副本没有 `hypothesis`，HamiltonianIR 的测试在那里跑不了。
- 183 没装 cmake：要编的先在 181 编好。
- 183 上有 `ananicy-cpp` 自动管优先级：ssh 起的作业已经在最低的 IDLE 档，不要再用 `chrt` / `renice` 改。
- 180、host-b 会读到 181 刚改过的文件的旧内容：先 `md5sum 绝对路径… | ssh <机器> bash experiments/2026-12-22_abi_v1/sync_180.sh`。181 读别的机器写的文件也一样，要 ssh 过去读。
- 脚本 source `env.sh` 之后，变量 `S`、`T`、`B`、`ENV`、`ROOT` 会被它改掉。
- 给别的机器用的二进制用 conda 编译器编（`scripts/build_all.sh`）：181 系统 g++ 的产物要求 AVX-512。
- cuEquivariance 必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`；host-b 用本地运行库 `<home>/molink_rt/`，例子 `experiments/2026-12-22_tyk2_mlmm/run.sh`。cueq 模型要在 2080 Ti 上导出。
- NFS 慢、cueq 环境读不动时，在 181 上仍可跑 MACE（jax 用 CPU）：`openmm_dev` 加本地软链接 `<home>/scratch/molink_cue_links/`，例子 `experiments/2026-12-24_hessian/run_gpu.sh`。
- git 只读查看用 `git -c safe.directory=<repo>`。

代码与验收：

- 几个 Context 可以共用一个 `MOLINKForce`：正在用哪个模块看 `molink.forces.lifecycle.identity(force, context, m)`，不看 `getModuleConfig`。
- `np.asarray` 会丢掉 OpenMM 的单位：收坐标、盒子先过 `molink.units.nm`。
- `molinkforce.MOLINKForce.cast(XmlSerializer.clone(f))`：先把 clone 的返回值留在变量里，否则对象已释放，进程 double free。
- 验收判据先量噪声再定：没有共享边向量时 JAX 模型的力不能逐位重复，能量最后一位会跳。
- Langevin 加机器学习势时 checkpoint 续跑不保证逐位，验收续跑用 Verlet。
