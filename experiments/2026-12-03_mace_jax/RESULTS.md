# MACE-OFF24 medium 经 JAX + cuEquivariance 在 OpenMM 进程内运行（B3 起步，2026-12-03 晚，kasuga01 2080 Ti）

用户 2026-12-03："来的 /home/ruigengji/MLP/mace里面 你找一个试试吧"。选 `MACE-OFF24_medium.model`：目录里最小（18 MB），是有机力场，覆盖 H、O，可直接用 water306。用户随后说"我着急 下班 你可以听一下了"，工作停在下面"停在哪"一节。

## 已做且通过

1. **提取**（`extract_mace.py`，openmm_dev，CPU，FP64）：用 mace 0.3.16 自带的 `convert_e3nn_cueq`（layout ir_mul）转成 cueq 版，导出各 cuet 模块的 `SegmentedPolynomial`（`off24m/polys.pkl`）、权重（`weights.npz`）和超参数（`config.json`）。在 cubic、md 两个构型上，e3nn 原版与 cueq 版能量完全相同，力相差 ≤ 1.1e-14 eV/Å。
2. **JAX 实现**（`mace_cueq.py`，molink.jaxmlp 按边适配器）：FP64 逐层与 mace torch 对拍（`check_layers.py`），每层差在 1e-14 量级；总能量差 5.8e-10 eV，力差 1.4e-14 eV/Å；边数与 mace 一致（24972 / 25338）。
3. **dtype 修正后的 GPU FP32**（`check2_cuda_*`）：uniform_1d 与 naive 的能量误差都是 2.5e-5 / 4.0e-5 eV，力误差 2.5e-5 / 1.9e-5 eV/Å，与 FP32 基线同一量级。

## 发现并已修的 bug（本窗口写的）

`mace_cueq.py` 里的 `np.sqrt(...)` 常数是 `np.float64` 标量，在 x64 下会把 FP32 数组提升成 FP64：径向 MLP、球谐及后续计算悄悄变成了 FP64。是 nsys 加 `--cuda-graph-trace=node` 时发现的：耗时最多的是 `volta_dgemm`。已改为 Python float，并在 forward 末尾检查各层 dtype。

修正**之前**跑的结果都标为 `*_x64bug`（`export_*`、`run_*`、`timing`、`nsys`），只作记录：
- 两臂在 OpenMM 里 7 帧都满足 B1 判据；
- 交替计时 cueq 43.2 ms/步、naive 74.6 ms/步，比值 0.579；
- 当时两臂都混有 FP64 计算，这组计时**不代表 FP32 性能**；准确度比较的两臂与基线用的是同一份代码，彼此仍可比。

nsys 的另一处更正：之前按默认 trace 得出的"GPU 大部分时间空闲"是错的，因为默认不展开 CUDA Graph 里的 XLA kernel；展开后 GPU 基本是满的。

## dtype 修正后的完整重跑（2026-12-04 凌晨，kasuga01 2080 Ti；用户："开干"）

`bash rerun_all.sh`：导出 → OpenMM 端到端加参照 → 交替计时 → nsys，耗时 961 s，退出码 0。

**结论：通过。** MACE-OFF24 medium（FP32）经正式路径在 OpenMM 进程里运行（进程不 import jax）。cueq 与 naive 两臂的 7 帧（单点 2 个构型 + 500 步闭环 5 帧）都满足 B1 判据；同卡交替计时 **cueq 6.61 ms/步，naive 38.31 ms/步，比值 0.172**。

### 导出

- cueq 臂：`molink.jaxmlp/2`，8 个 plan（两层的 conv_tp、symmetric contraction，前向和反向各一），handle 0–7；StableHLO 含 8 个 `uniform_1d_cuda`。
- naive 臂：`/1` 格式，无 custom_call。

### OpenMM 对拍（`run_cueq/`、`run_naive/`）

- 参照用本实现的 FP64 naive，已证实与 mace torch FP64 逐层一致；基线用 FP32 naive；两者都在 OpenMM 读回的坐标上计算。
- 能量噪声取 5 Context × 20 次的实测极差，为 1.178e-2 kJ/mol（1 个 FP32 ulp）。
- cueq 臂：能量误差 ≤ 1.03e-2 kJ/mol（总能量约 −2.05e7 kJ/mol）；力误差 ≤ 3.43e-2 kJ/mol/nm（|F| 最大 13478）；7 帧全部通过。naive 臂同样 7 帧通过。
- 首个 Context 创建耗时 16.3 s，其中 8 个 plan 回放 14.6 s（NVRTC 编译）；之后每个 Context 约 0.5 s，回放 0 s。

### 计时（`timing/`）

同一进程、同一初态，Verlet 0.5 fs，cueq 与 naive 交替各 6 轮 × 100 步，每轮前 GPU 上都没有其他进程：

| 臂 | 6 轮（ms/步） | 中位数 |
|---|---|---:|
| cueq | 6.586–6.630 | 6.607 |
| naive | 38.191–38.531 | 38.311 |

只是 2080 Ti 上的冒烟级参考值；B3 的正式计时在 fulda 做。

### nsys（`nsys/*_node`，`--cuda-graph-trace=node`，取第 31 步起的稳态段）

| | cueq | naive |
|---|---:|---:|
| 每步墙钟 / GPU 忙碌 | 6.516 / 6.388 ms | 37.699 / 37.559 ms |
| cuEquivariance kernel（`mace_*`） | 2.186 ms（34.2%） | — |
| XLA gemm（sgemm） | 3.293 ms（51.6%） | 20.15 ms（53.6%） |
| 其他 XLA 融合 / cub | 0.847 ms | 17.35 ms |
| OpenMM | 0.062 ms | 0.061 ms |
| dgemm | 0 | 0 |

- 实际执行的是 cuEquivariance 用 NVRTC 现编的 kernel，名字里带有 plan 名，如 `mace_int1_conv_tp_algo1_4`、`mace_int1_conv_tp_jvp111_T_*`。
- cueq 臂剩下的大头是 linear / skip_tp 这些走 naive 路径的 XLA sgemm，下一步可以考虑换成 cue 的 `indexed_linear` 等。
- 修正前（`*_x64bug`）cueq 为 43.2 ms/步，主要耗在 FP64 dgemm 上。

## 后续（2026-12-05 整理）

- fulda 正式计时已做（加了 openmm-ml + mace-torch 臂）：`../2026-12-04_mace_fulda/RESULTS.md`。
- 首次启动加速：`../2026-12-04_cueq_cache/RESULTS.md`。运行时必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`。
- 每步时间构成与可砍项（径向 MLP 算了两遍、约 20% 边槽位是空槽、skip_tp 多算了 9 种元素）：见 fulda 文档的同名一节。2080 Ti 上 gemm 占比更高（52%），推断是同一批来源（2080 Ti 上没有按 grid 细拆）。
- 适配器目前在实验目录（`mace_cueq.py`、`extract_mace.py`）；转进 `molink/jaxmlp/models/` 之前先问用户。
