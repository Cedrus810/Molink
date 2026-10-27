# MOLINK（代码仓，research scaffold v0.1）

设计文档：`MOLINK_ARCHITECTURE_DESIGN_v0.1.md`；施工计划：`MOLINK_CONSTRUCTION_PLAN_v0.1.md`。
本仓当前状态：**按计划"先把代码堆起来"** —— Python 侧（manifest / Scheduling IR / legality / scheduler / CLI / 缓存）已实现并有单测；OpenMM/Torch 通路与 CUDA 侧是可编译骨架，等上 GPU 机器修。

## 目录

```
molink/            Python 包：manifest、ir、legality、scheduler、cache、cli
schemas/           module-manifest / schedule-ir 的 JSON Schema
sdk/               C ABI 头文件 + Tool S (harmonic) 示例模块（CPU 参考 + CUDA 骨架）
adapters/          OpenMM 插件骨架（Tier 0，SKELETON 状态）
bench/             harness：workload 生成、run.py（变体 M/A/B/C/D/E）、nsys 分析
compiler/          占位（IR 暂住 molink/ Python 包；MLIR 决策推迟到 G3 评审，ADR-002）
runtime/           占位（执行引擎在 Phase 3；plan 的 dry-run 走 `molink plan replay`）
tests/             unittest（无 GPU 可跑全部纯 Python 测试）
demos/             一条命令演示
docs/              BASELINE_AUDIT.md 等交付物占位
env/               版本锁定表（Day 0）
```

## 快速验证（登录节点，无需 GPU）

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
# 端到端：manifest 校验 → 合并 IR → legality → 调度 → plan.json → dry-run 重放
PYTHONPATH=. python -m molink.cli module inspect sdk/examples/tool_s/manifest.yaml
PYTHONPATH=. python -m molink.cli build --modules sdk/examples/tool_s/manifest.yaml --out build/
PYTHONPATH=. python -m molink.cli plan replay build/plan.json
bash demos/demo.sh
```

## bench（需 OpenMM 机器）

```bash
python bench/workloads/generate.py --preset water_1k --out bench/workloads/water_1k
python bench/run.py --workload bench/workloads/water_1k --variant M --steps 2000
python bench/analyze.py report.nsys-rep --out runs/analysis.json
```

## 状态表（2026-10-25 晚，登录节点 + openmm_dev，HANDOFF T1–T6/T8 完成）

| 组件 | 状态 |
|---|---|
| manifest / IR / legality / scheduler / cache / CLI | ✅ 48 单测全绿；demo 通过 |
| C ABI 通路（ctypes 驱动真实 .so） | ✅ 能量 rel <1e-12、力 <1e-6 对照 oracle；负向测试通过 |
| Tool S CUDA `.so` | ✅ 编译通过（sm_86+sm_89）；数值验证待 GPU（libcudart 风险见 locks.md） |
| bench 变体 M | ✅ Reference 22.2 steps/s；CPU 平台 534 steps/s @ water_1k |
| bench 变体 A | ✅ openmm-torch 1.5 TorchForce，Reference 21.2 steps/s（插件税 ~4.5%） |
| **bench 变体 A2（MM+MLP 混合）** | ✅ **openmmml MACE 30 原子 ML 区，Reference 2.1 steps/s（MACE 主导，无重叠——Tier 0 形态的实测印证）**；修出两个真 bug：`Context.setState` 在混合系统上段错误（绕开）、`returnEnergyType='energy'` |
| **锚点 2 descriptor MLP 金标准** | ✅ numpy 手写 VJP == torch autograd（3.7e-16）== 有限差分（1.3e-10）三方咬合；`sdk/examples/mlp_anchor/` |
| **AOTInductor 依赖实证** | ✅ **纯 C++ 加载器跑通 anchor2.pt2（无 Python 进程，输出对 numpy 金标准偏差 4e-15）；产物无 libpython 依赖但硬链 libtorch**——ARCH §7 三档术语实测成立；`docs/AOT_DEPENDENCY_AUDIT.md` |
| **OPENMM_HOOK_MAP** | ✅ 执行序/ForceImpl 契约/force groups/Tier 1 最小切面已侦察；`docs/OPENMM_HOOK_MAP.md` |
| bench 变体 B | ⏸ CUDA Graphs 是核心，必须 GPU 节点 |
| 变体 C/D/E | ⏸ TODO（依赖 Phase 1 插件 / Phase 2 / Phase 3） |
| OpenMM 插件 adapters/ | SKELETON（需 OpenMM 开发头文件机器） |
| nsys analyze.py | 待 GPU 节点真报告校准 |

T7（GPU 节点任务包）待办清单见 `docs/HANDOFF_EXECUTION_PLAN.md` §3-T7。

注意：本仓**未做 git init**（遵守全局规矩：git 操作需当次明确允许）。
