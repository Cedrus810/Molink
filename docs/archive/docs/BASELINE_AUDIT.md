# BASELINE_AUDIT.md（Phase 0 交付物，占位）

> **已封存(2026-11-16,用户"你清理清理 我叫你清理文档")。不读、不当现状;见 `docs/archive/README.md`。**

> 数据来自 `bench/run.py` + `nsys profile --trace=cuda,nvtx` + `bench/analyze.py`。
> 每行结论必须能落到 `env/locks.md` 的一台机器/一张卡。G0 判定写在本文件末尾。

## 矩阵（待填）

### CPU 侧先行数据（登录节点，openmm_dev，2026-10-25；仅 harness 验证，不进 G0 判定）

water_1k（1020 原子），Reference 平台，100 步 chunk 25：

| 变体 | 平台 | steps/s | 说明 |
|---|---|---|---|
| M 纯 MM | Reference | 22.2 | LangevinMiddle 300K |
| A MM+openmm-torch(harmonic) | Reference | 21.2 | TorchForce 1.5, TorchScript 单参数模型 |
| A2 MM+MLP(openmmml MACE 混合) | Reference | 2.1 | 30 原子 ML 区, 随机权重 float64, MACE≈480ms/步主导 |

解读（CPU, 仅供 harness 校验）: A vs M 显示 TorchForce 插件税在 CPU Reference 上 ~4.5%；
A2 显示 PythonForce 回调路径下 MLP 完全主导, MM/ML 间无重叠（这正是 ARCH §0.1 描述的
"外层无法观察 MLP 内部依赖"的形态）。GPU 结论待 T7。

### GPU 矩阵（待填）

| 体系 | 变体 | GPU | step P50 (ms) | host sync/步 | H2D+D2H B/步 | top kernel |
|---|---|---|---|---|---|---|
| water_1k | M | TODO | | | | |
| water_1k | A | TODO | | | | |
| water_1k | B | TODO | | | | |
| water_10k | M/A/B | TODO | | | | |
| water_100k | M/A/B | TODO | | | | |

## 瓶颈排行榜（待填）

1. TODO — 每条注明归因：`调度边界` / `物理必需` / `框架税`（引用 timeline JSON 证据路径）

## G0 判定

- [ ] 至少 2 个（体系 × MLP）组合中，≥15% step 时间可归因于模块边界的同步/拷贝/launch
- 结论：TODO（通过 → 进入 Phase 1 全量；不过 → 按 §11 止损表收缩）
