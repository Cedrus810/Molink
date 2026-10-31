# T0 启动时间分段（2026-10-27，181 kasuga01）

对应 `docs/TODO.md` §4.2 T0。脚本 `startup_probe.py`，原始数据 `results.json`，日志 `run.log`。

## 设置

- 机器：181（kasuga01），负载 0.2；环境 `openmm_dev`（在 NFS `192.168.1.95:/home/ruigengji` 上）。
- 只用 CPU：`CUDA_VISIBLE_DEVICES=""`、`JAX_PLATFORMS=cpu`、OpenMM Reference 平台；`OMP/MKL/OPENBLAS_NUM_THREADS=8`。
- 每条路径用新解释器连跑两遍（rep 1、rep 2），中间什么都不做。两遍做的计算完全相同，唯一的差别是 rep 2 时操作系统文件缓存已热。
- A2 路径与 `bench/run.py` 变体 A2 相同：water_1k_v2 + openmmml MACE（随机权重）30 原子 ML 区。

## 结果（秒）

| 阶段 | A2 rep 1 | A2 rep 2 |
|---|---|---|
| import openmm | 3.78 | 0.40 |
| import torch | 25.48 | 0.91 |
| import openmmtorch | 1.14 | 0.04 |
| **import mace** | **83.65** | 2.86 |
| import openmmml | 0.27 | 0.01 |
| 读 workload | 0.24 | 0.03 |
| createMixedSystem（含加载模型） | 3.68 | 0.24 |
| 建 Context + 首次能量 | 0.40 | 0.24 |
| 第 1 步 | 0.47 | 0.48 |
| 第 2–6 步（5 步） | 0.44 | 0.44 |
| **子进程总墙钟** | **120.5** | **6.5** |

| 阶段 | JAX rep 1 | JAX rep 2 |
|---|---|---|
| import jax | 20.18 | 0.58 |
| backend 初始化 | 0.80 | 0.12 |
| 首次 jit（编译） | 0.58 | 0.18 |
| **子进程总墙钟** | **21.8** | **1.1** |

## 读法

- 两遍做的计算一模一样，第二遍快了 18 倍（A2）和 19 倍（JAX）；步进时间两遍相同（约 0.09 s/步）。所以 CPU 上的慢加载几乎全部是**冷读文件**（import 阶段），不是计算、模型构建或 JIT 编译。这是能区分"I/O vs 计算"的对照，结果支持 I/O。
- 最大的一项是 `import mace`（84 s，占 70%），其次 `import torch`（25 s）、`import jax`（20 s）。
- **没有坐实的：** "冷读慢"是不是 NFS 本身造成的。要坐实，需要同一环境放在本地盘上再跑一次对照，本次没做。rep 1 也不保证完全冷（别人的进程可能已缓存了部分文件）。
- **没测的：** GPU 路径（CUDA context、`libtorch_cuda` 初始化、cuBLAS、TorchForce 的 CUDA Graphs 预热）。以前记录的"`import torch` 超过 2 分钟"（openmm-ES `CLAUDE.md`）本次未复现：本次最慢一遍 25 s。
- 每个配置只跑了一次，没有重复统计。
