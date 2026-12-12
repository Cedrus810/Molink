# MOLINK — 可重链接的 OpenMM 异构调度运行时(研究脚手架)

[English](README.md) | [简体中文](README.zh.md)

项目定位、设计语言、当前能力边界与论文证据路线（2026-11-07）：
[项目定位与论文主线](docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md)。
下方带日期的状态段落保留早期开发快照。

MOLINK 探索分子模拟的 CPU/GPU 异构执行:把体系切成模块(例如 GPU 上的 ML 区 + 其余的经典 MM 区),用 module manifest 描述、编译成调度 IR、做合法性检查、再调度让独立区域重叠执行。Python 侧(manifest / 调度 IR / legality / scheduler / CLI / 缓存)已实现并有单测;OpenMM/Torch 通路与 CUDA 侧是可编译骨架,等上 GPU 机器修。

合并进展（2026-10-30）：正式 C++ OpenMM 插件在 `projects/openmm-kokkos/`；
`adapters/openmm_plugin/` 是已停用的历史骨架。M1 搬迁验证为 CUDA 83/83；
M2 抽公共层后仍未编译、未运行。验证入口见 `experiments/2026-10-30_M2_validation/README.md`。

更新（2026-11-11）:openmm-kokkos 插件源码已入库（`projects/openmm-kokkos/`——neighbor-pair
CUDA 后端、kernel 注册、reference 后端、测试与基准脚本;第三方源码、构建产物与基准体系留本地）。
邻居表设计见 `docs/NEIGHBOR_LIST_DESIGN.md`;neighbor pairs/perf 的 RESULTS 在 `experiments/`。

更新（2026-12-06）:当前推进最快的是 JAX-MLP 导出路径（`molink/jaxmlp/`、`docs/JAX_MLP_DESIGN.md`）。
**路线 B:导出的模型里可以带厂商 kernel**——导出器接受 `--custom-call-lib cueq`,cuEquivariance 的
`uniform_1d` 在 OpenMM 进程内运行,MD 进程不 import jax、不 import torch。MACE-OFF24 medium
（306 个水分子,RTX 5090）:**cueq 1.914 ms/步**,纯 JAX 6.575,openmm-ml+mace-torch 26.80;首次启动
79–556 s 降到 10–17 s（`experiments/2026-12-04_cueq_cache/RESULTS.md`）。组合示例:已有 JAX 势 +
KERNELCRAFT bias 同在一个 Context（32 个 CV 不融合约 +217 µs/步）。论文草稿:`docs/PAPER_DRAFT_v5.md`;
一页状态:`docs/STATE.md`;最新交接:`docs/HANDOFF_2026-12-04.md`。

更新（2026-12-09）:三层底座与 JAX 力模块底座都已可用——MOLINK runtime、KERNELCRAFT
（`compiler/kernelcraft/`）、HamiltonianIR（`physics/hamiltonianir/`）和 JAX 力模块底座
（`molink/jaxmlp/`、`sdk/modules/jax_mlp/`）。12-07 之后:`resume_from` 先校验旧恢复点、再改动任何
东西,`molink run` 的 checkpoint 按步编号;力模块可以经 HamiltonianIR 准入(ADR-008;pair_mlp 与 DPA4
在 2080 Ti 和 5090 上通过);JAX 边容量溢出改为在结果提交前停下;KERNELCRAFT 新增二面角共享模板
（默认关:只有 CV 多时才更快）、三斜盒和设备端错误上报(ABI 14)。`pair_radial="index"` 后
MACE-OFF24 medium 在 5090 上为 **1.785 ms/步**。各项证据见 `docs/STATE.md` §3。

> **运行 cuEquivariance 模型必须设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**（写进运行脚本,不写进代码;
> 见 `experiments/2026-12-04_cueq_cache/RESULTS.md`）。

- 架构设计:`MOLINK_ARCHITECTURE_DESIGN_v0.1.md`
- 施工计划:`MOLINK_CONSTRUCTION_PLAN_v0.1.md`
- KERNELCRAFT:设计套件在 `docs/KERNELCRAFT_*.md`,实现在 `compiler/kernelcraft/`
  (IR、lowering、CUDA 后端、OpenMM 接缝);V0/V1 已有宿主内力区域、融合与二面角算子
- HamiltonianIR:`physics/hamiltonianir/`(observer 与力模块的契约与准入;ADR 在其 `docs/adr/`)
- 交付物与审计:`docs/`(基线审计、AOT 依赖实证、OpenMM hook 侦察、交接执行计划;已封存的在
  `docs/archive/`)

## 目录

```
molink/     Python 包:manifest、调度 IR、legality、scheduler、cache、CLI;
            runtime/（段循环、checkpoint、molink run）、forces/ 与 observer/（模块准入）、
            jaxmlp/（导出路径、JaxForce、cuEquivariance 路线）
schemas/    module-manifest / schedule-ir 的 JSON Schema
sdk/        C ABI 头文件、示例模块和 sdk/modules/jax_mlp（JAX-MLP 模块）
adapters/   已停用的 OpenMM 历史骨架(构建/加载入口关闭)
projects/   正式 OpenMM 插件实现(openmm-kokkos 合并目录)
compiler/   KERNELCRAFT:step 内 GPU 执行图编译器(kernelcraft/)
physics/    HamiltonianIR:准入 observer 与力模块的契约层
bench/      harness:workload 生成、run.py(变体 M/A/B/C/D/E)、nsys 分析
runtime/    顶层的占位目录(运行时在 molink/runtime/)
tests/      unittest(无 GPU 可跑全部纯 Python 测试)
demos/      一条命令演示
docs/       交付物(已封存的在 docs/archive/)
env/        版本锁定表(Day 0)
```

## 快速验证(登录节点,无需 GPU)

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
# 端到端:manifest 校验 → 合并 IR → legality → 调度 → plan.json → dry-run 重放
PYTHONPATH=. python -m molink.cli module inspect sdk/examples/tool_s/manifest.yaml
PYTHONPATH=. python -m molink.cli build --modules sdk/examples/tool_s/manifest.yaml --out build/
PYTHONPATH=. python -m molink.cli plan replay build/plan.json
bash demos/demo.sh
```

## bench(需 OpenMM 机器)

```bash
python bench/workloads/generate.py --preset water_1k --out bench/workloads/water_1k
python bench/run.py --workload bench/workloads/water_1k --variant M --steps 2000
python bench/analyze.py report.nsys-rep --out runs/analysis.json
```

## 状态要点(2026-10-25)

- manifest / IR / legality / scheduler / cache / CLI:48 个单测全绿,demo 通过。
- C ABI 通路(ctypes 驱动真实 `.so`):能量 rel < 1e-12、力 < 1e-6 对照 oracle;负向测试通过。
- Tool S CUDA `.so`:编译通过(sm_86+sm_89);数值验证待 GPU 节点。
- bench 变体 M:Reference 22.2 steps/s;CPU 平台 534 steps/s @ water_1k。
- bench 变体 A(openmm-torch 1.5 TorchForce):Reference 21.2 steps/s(插件税 ~4.5%)。
- bench 变体 A2(MM+MLP 混合,openmmml MACE 跑 30 原子 ML 区):Reference 2.1 steps/s——MACE 主导、无重叠,Tier 0 形态的实测印证;修出两个真 bug(混合系统上 `Context.setState` 段错误、`returnEnergyType='energy'`)。
- 锚点 2 descriptor MLP 金标准:numpy 手写 VJP == torch autograd(3.7e-16)== 有限差分(1.3e-10)三方咬合。
- AOTInductor 依赖实证:纯 C++ 加载器跑通 anchor2.pt2(无 Python 进程,对 numpy 金标准偏差 4e-15);产物无 libpython 依赖但硬链 libtorch——见 `docs/archive/docs/AOT_DEPENDENCY_AUDIT.md`。
- 变体 B(CUDA Graphs)与 C/D/E:待 GPU 节点 / 后续阶段。OpenMM 插件 adapters 仍是骨架。

GPU 节点任务包(T7)见 `docs/archive/handoffs/HANDOFF_EXECUTION_PLAN.md` §3-T7(2026-11-16 已封存;现状见 `docs/INDEX.md`)。

## 许可证

MIT——见 [LICENSE](LICENSE)。
