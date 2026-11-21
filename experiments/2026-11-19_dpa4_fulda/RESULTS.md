# DPA4 在 fulda（RTX 5090，sm_120）上：jax_dpa4、DeepmdForce、同进程共存（2026-11-19）

用户原话（2026-11-19）："直接 fulda跑"。前文：`experiments/2026-11-19_dpa4_openmm/RESULTS.md`（2080 Ti 冒烟）、`experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md`（共存，181 + fulda）。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§2 | 5090 上 TF32 让 jax_dpa4 算错（已修）；ptxas 坑；计时 |
| `experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md` | 两个插件同一 Context 时 DeepmdForce 结果变化（未解决） |

## 0. 怎么跑的

- `run_fulda.sh`，setsid nohup 后台，PID 见 `pids.txt`（第一个数是外层 `bash -c`）。两轮：
  - 第 1 轮 19:16–19:25（`run1_default.txt`）：`models/`（导出时 matmul 精度 DEFAULT）→ jax_dpa4 单点 6/6 FAIL；冻结 `.pt2` 失败（找不到 ptxas-blackwell）。
  - 第 2 轮 19:25–19:32（`run.txt`）：`models_hp/`（导出时 matmul 精度 highest）+ 冻结设 `TRITON_PTXAS_BLACKWELL_PATH`，全部跑完。
- 启动前 fulda：load 0.00–0.81，GPU 0 %、2 MiB、无计算进程（每轮单独查过）。
- MOLINK 插件：`build/np-20261110T155946`（只有 sm_75 cubin + sm_75 PTX，在 5090 上现场 JIT）；jax_dpa4 模块用 conda g++ 重建（`build/`）；`.pjrt` 在 fulda 上用 `jaxc` 编（15–34 s/个）。
- DeepmdForce：OpenMMML-DPA4C `build/python`（按原样使用）+ 在 fulda 上新冻结的 `frozen_dpa4_mini_graph_t2_sm120.pt2`（原 `.pt2` 只有 sm_75 cubin，281 个，不能在 5090 上跑）。环境 `openmm_dpa4c`、`openmm_dev` 只运行，没装没改。

## 1. jax_dpa4 在 5090 上：TF32 让结果出错（已修，根因已确认）

| | 第 1 轮（导出 DEFAULT） | 第 2 轮（导出 highest） | 2080 Ti（DEFAULT，`2026-11-19_dpa4_openmm`） |
|---|---|---|---|
| 单点 6 项 | **6/6 FAIL**：cubic \|dE\| 5.0、max\|dF\| 22；edge_in max\|dF\| 0.77（max\|F\| 257） | **6/6 PASS**：cubic \|dE\| 2.5e-3、max\|dF\| 5.8e-2 | 6/6 PASS，误差同第 2 轮 |
| 同构型重复计算之差（cubic） | \|dE\| 0.51、max\|dF\| 7.6 | 7.2e-5 / 5.3e-3 | 1.9e-4 / 5.9e-3 |
| ms/步（306 原子，shim 开） | 12.7 | **14.2** | 72.2 |

- 两轮之间只改了一处：导出时 `jax.default_matmul_precision("highest")`，StableHLO 里 193 个 `dot_general` 的精度从 DEFAULT 变为 HIGHEST（`models/` 与 `models_hp/` 的 `model.mlir`）。CPU 参照逐位不变。→ **根因 = 5090（Ampere 以后）上 XLA 对 DEFAULT 精度的 float32 矩阵乘走 TF32**；2080 Ti 没有 TF32，所以那边没出问题。deepmd 冻结 `.pt2` 时也设 `DP_TF32_INFER=0`。
- 修法：`sdk/examples/jax_dpa4/export_dpa4.py` 加 `--matmul-precision`，默认 `highest`，记进 `meta.json`。

## 2. 冻结 sm_120 的 `.pt2`（DP_TRITON_INFER=2）

- 第 1 轮失败：`torch._inductor.exc.InductorError: RuntimeError: Cannot find ptxas-blackwell`（`freeze_t2_run1_noptxas.log`）。Triton 在 sm_100 以上找 `ptxas-blackwell`；它的退路是 `$CONDA_PREFIX/bin/ptxas`，而我直接调 env 里的 python、没激活环境，`CONDA_PREFIX` 为空。
- 第 2 轮设 `TRITON_PTXAS_BLACKWELL_PATH=openmm_dpa4c/bin/ptxas`（CUDA 12.9，支持 sm_120），冻结用时 228 s（编译缓存在 fulda 本地盘 `/home/cyanus/inductor_cache/dpa4`）。deepmd 日志：5090 的 Triton 启动表已覆盖这些形状，不用调参。

## 3. 计时（5090，306 原子水，Verlet 0.5 fs，mixed，预热 20 步后 200 / 100 步）

| | shim 开 | shim 关 | 2080 Ti（183） |
|---|---|---|---|
| DeepmdForce（`.pt2` 2 档） | 5.02 ms/步（`control_shim.log`） | 5.14（`control_noshim.log`） | 14.3 |
| jax_dpa4（highest，容量 = 全部原子对） | 14.2–14.3 | 21.2 | 72.2 |
| 两者同一 Context | 19.6 | 22.2 | 82.5（181） |

- 5090 上 jax_dpa4 是 DeepmdForce 的约 2.8 倍（2080 Ti 上约 5 倍）。shim 对 DeepmdForce 几乎没影响，对 jax_dpa4 有影响（关 shim 慢约 50 %）。
- 对照组单点（md 构型）：\|dE\| 3.6–4.6e-4，max\|dF\| 2.1–3.3e-3。

## 未确认（Claude 推断）

- 第 1 轮重复计算差异大（0.5 kJ/mol）也是 TF32 引起的：舍入误差大了约 1000 倍后，原子累加顺序不定带来的差异跟着放大。未单独验证。
- 第 2 轮 jax_dpa4 比第 1 轮慢 12 %（14.2 vs 12.7 ms）是不用 TF32 的代价。
