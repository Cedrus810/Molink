# 环境版本锁定表（Day 0 交付物，按机器逐卡记录）

> 纪律：任何 benchmark 结论必须能落到本表的一行。升级任何组件 = 重新跑消融矩阵。

## 机器 / GPU 矩阵

| 机器 | GPU | 架构 (sm) | 驱动 | CUDA toolkit | 备注 |
|---|---|---|---|---|---|
| 登录节点（当前开发机） | 无 GPU | — | — | env 内 nvcc 12.9 | `openmm_dev` mamba 环境；CPU/Reference 平台 |
| TODO-3090 | RTX 3090 | sm_86 | TODO | TODO | |
| TODO-4090 | RTX 4090 | sm_89 | TODO | TODO | |

## 软件栈（每张卡一行，禁止混用结论）

| 组件 | 版本 | 来源/固定方式 | 记录日期 |
|---|---|---|---|
| OpenMM | **8.5.2**（仅 Reference/CPU 平台，无 CUDA 平台） | mamba env `openmm_dev` | 2026-10-25 |
| openmm-torch | **1.5**（`import openmmtorch`，**包名无下划线**） | mamba env `openmm_dev` | 2026-10-25 |
| PyTorch | 2.12.0（cu129 构建；**CPU 模式本节点可用**，CUDA 后端需 GPU 节点） | mamba env `openmm_dev` | 2026-10-25 |
| Python | 3.12.13 | mamba env `openmm_dev` | 2026-10-25 |
| numpy | 2.5.4 | mamba env `openmm_dev` | 2026-10-25 |
| PyYAML | 6.0.3 | mamba env `openmm_dev` | 2026-10-25 |
| gcc / g++ | 14.3.0（conda-forge，env 内） | mamba env `openmm_dev` | 2026-10-25 |
| nvcc | 12.9（release 12.9, V12.9.86） | mamba env `openmm_dev` | 2026-10-25 |
| Nsight Systems | **节点无 nsys**（GPU 节点走集群模块加载） | TODO | — |

### openmm-torch 1.5 实测接口事实（消融表 A 行的执行路径依据）

- Python 层**只导出 `TorchForce`**；`PythonTorchForce` 是更新版本才有的
  （ARCH §2 引用的 README 描述对应 master/更新版，与 1.5 不一致——已核实）。
- 模型是 TorchScript 文件：`TorchForce("model.pt")`；**`forward(positions)` 单参数**，
  传 `(positions, box)` 会报 missing value for 'box'；box 仅在
  `TorchForce.setUsesPeriodicBoundaryConditions(True)` 时传入。
- 插件形态：`libOpenMMTorchReference.so` / `libOpenMMTorchCUDA.so` /
  `libOpenMMTorchOpenCL.so`；本节点 Reference kernel 可用，CUDA kernel 待 GPU 节点。
- import 时有 `simtk.openmm` deprecation 警告（SWIG 绑定层，无害）。

### openmmml 1.6 + mace 0.3.16 实测接口事实（2026-10-25，变体 A2 依据）

- **`Context.setState(state)` 在 openmmml 混合系统上段错误**（openmm 8.5.2 互操作 bug；
  二分定位：setPositions+setVelocities+box 全部正常）。harness `_run_steps` 已改为手工
  应用 state 各字段，所有变体统一绕开 setState。GPU 节点若升级 OpenMM 需复测此 bug。
- openmmml MACE 后端默认取模型输出键 `interaction_energy`（预训练 MACE 有，自建随机
  模型没有）→ `createMixedSystem(..., returnEnergyType="energy")` 显式指定。
- `MLPotential('mace', modelPath=...)` 内部 `torch.load`：torch≥2.6 需 `weights_only=False`
  （harness 以 scoped monkeypatch 处理，仅限本仓自建模型文件）。
- openmmml 混合系统的 ML force 是 **OpenMM `PythonForce`**（forceGroup=1），每步 Python
  回调、内部用 mace 的 `get_neighborhood`——正是 ARCH §0.1 的"外层不可见"路径。
- A2 稳态数字与更多坑：见 `docs/BASELINE_AUDIT.md` CPU 侧表。

### 本节点（无 GPU 登录节点）能力边界

- 有：openmm Reference/CPU 平台、openmm-torch 1.5（Reference kernel）、torch CPU、
  nvcc 编译、gcc/g++。
- 无：GPU/nvidia-smi、CUDA 平台运行、CUDA Graphs（变体 B 的核心）、nsys。
- CPU 侧消融数据（M vs A）只用于 harness 验证，**不进入 G0 判定**（G0 必须 GPU timeline）。

**⚠️ 已记录的版本混用风险（2026-10-25）**：`build/libmolink_tool_s_cuda.so` 用 env 内
nvcc 12.9 编译（fatbin sm_86+sm_89），但登录节点动态加载时 `libcudart.so.12` 解析到
`/home/apps/cuda/12.4`。上 GPU 节点跑之前必须显式
`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` 固定到 12.9 的
libcudart（或统一改用系统 12.4 工具链重编译），并把实际组合补进本表。

## Conda 快照

```bash
# 每台机器入库一份，重建用
conda env export > env/conda-<machine>.yml
```

## 集群纪律（对应 CONSTRUCTION_PLAN §2）

- 编译临时目录 / ccache / nsys 中间产物 → 节点本地 `/tmp` 或 scratch，不落 NFS。
- 编译缓存成品 bundle → NFS 共享（带 per-node lock）。
- benchmark 走 PBS 交互式（`qsub -I`）或指定脚本；**CI 不自动投 PBS 作业**。
- benchmark 一律独占 GPU，报告写明卡型号 + 驱动版本。
