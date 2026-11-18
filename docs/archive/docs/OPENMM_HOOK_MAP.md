# OPENMM_HOOK_MAP.md — OpenMM 8.5.2 调度边界侦察(HANDOFF T8,Phase 3 预研)

> **已封存(2026-11-16,按代码核实后清理;用户"完全清理")。不读、不当现状;见 `docs/archive/README.md`。**

> 只读研究,不改源码(纪律 4)。证据 = 本地头文件(`$CONDA_PREFIX/include/openmm/…`,标注行号)
> + 本会话早前对 openmm-torch 上游源码的核实(README/CudaTorchKernels.cpp,带 URL)。
> 读者:Phase 3(Tier 1 enhanced backend)的实现者。

## 1. 一步之内发生了什么(执行序,8.5.2)

```text
Integrator::step(n)
  ├─ ContextImpl::updateContextState()            internal/ContextImpl.h:236
  │    └─ 每个 ForceImpl::updateContextState()     internal/ForceImpl.h:79/83
  ├─ ContextImpl::calcForcesAndEnergy(includeForces, includeEnergy, groups)
  │      (ContextImpl.h:209)
  │    └─ 遍历 getForceImpls() (ContextImpl.h:240):
  │         ForceImpl::calcForcesAndEnergy(...)    internal/ForceImpl.h:96  ← 每个 Force 一次
  └─ 积分器用力的和推进
```

关键结构事实:
1. **force 顺序 = System 里 Force 的添加顺序**,每个 Force 一个 ForceImpl,循环里串行调用;
   循环内部对上层完全不透明。
2. **`groups` 位掩码是 OpenMM 唯一现成的"分区"机制**(force groups):只支持
   "整组求值/整组跳过/组间能量拆分",不是 kernel 级 DAG。
3. ForceImpl 契约极窄:`initialize / calcForcesAndEnergy / updateContextState /
   getDefaultParameters / getKernelNames`(ForceImpl.h:64–105)。没有任何
   "我要贡献 event/stream/子任务图" 的口子。

## 2. Tier 0(标准插件,无 fork)能拿到什么

| 钩子 | 能做 | 不能做 |
|---|---|---|
| `MOLINKForce::createImpl` → 自定义 ForceImpl | 每步拿到回调权;内部随便怎么调度自己的模块 | 插不进 OpenMM 内置 kernel 的执行序 |
| force group(如 MOLINKForce group=1) | 让能量分账、按组求值;A2 已用(forceGroup=1) | 组内/组间 kernel 级重叠 |
| PythonForce / TorchForce(既有插件) | 作为 opaque 节点挂进我们的 IR(ARCH §4.3 Opaque 档) | 看到其内部任务 |

**Tier 0 的结论已被 A2 实测印证**:openmmml 的 ML force 是 group 1 的 PythonForce 回调,
MM(group 0)与 MLP 之间无任何重叠机会(BASELINE_AUDIT CPU 表:A2 = 2.1 steps/s,
完全由 MACE 主导)。

## 3. openmm-torch 1.5 路径的已知同步点(去框架化的直接靶子)

上游 master 已核实(`CudaCalcTorchForceKernel`,openmm/openmm-torch):
- `prepareTorchInputs()`:拷贝输入 kernel 后、切 PyTorch 上下文前 `cuCtxSynchronize()`;
- `addForces()`:切回 OpenMM 上下文前一次、addForces kernel 后又一次(共 3 处);
- `execute()`:`energyTensor.item<double>()` 隐式 host 同步(读能量标量)。

本环境装的是 1.5 二进制(`lib/plugins/libOpenMMTorchCUDA.so`),其行为**须在 GPU 节点
用 nsys 复测**(T7-4),不能拿 master 源码直接等同 1.5。Reference kernel(本节点已跑)
无 CUDA 同步问题,但每步走完整 Python/TorchScript 调用。

## 4. Tier 1 最小 patch 切面(提案,与 ADR-003/008 对应)

要做的三件事,按侵入度升序:

1. **buffer views**:暴露 `CudaContext` 的 posq / force / boxV ir(设备指针 + 形状 +
   元素序)给 MOLINK 模块,免 host 往返。切点:`CudaPlatform` 的 data 结构,不改执行序。
2. **event/stream hook**:让 SchedulableForce 在 `calcForcesAndEnergy` 里登记
   (stream, pre-event, post-event);ContextImpl 在调用该 ForceImpl 前后插入 wait/signal。
   切点:`ContextImpl::calcForcesAndEnergy` 循环体内,每 impl 前后两个 hook 点。
3. **ExecutionGraphProvider**(ARCH §8 Tier 1 的接口名): ForceImpl 可选实现
   `getExecutionGraph()`;ContextImpl 若发现所有 impl 都 opaque,则行为与现在逐位一致
   (兼容红线)。

明确**不是** Tier 1 范围:PME/FFT 内部任务化、约束 kernel 重排、integrator 改造。

## 5. 与上游的关系(ARCH 风险清单"维护 fork"条)

- 本环境可见实验室已有 OpenMM 插件工程(openmm-dynamicgraph/openmm-ensemble/openmm-orca
  editable 安装),patch 式上游化是本组既有习惯;Tier 1 补丁按"可上游"标准写(CP §6)。
- 8.5.2 与 master 的行为差异点之一已实测:`Context.setState()` 在 openmmml 混合系统上
  段错误(env/locks.md 有记录)——**Tier 1 分支必须从 8.5.2 起 rebase 测试,不能只测 master**。

## 6. 给 T7(GPU 节点)的侦察任务补充

用 nsys 核实(对应第 3 节):openmm-torch 1.5 CUDA kernel 的实际 sync 次数/步;
`MOLINKPlatform` 对照组(变体 M,无 torch)的 force 循环 baseline;A2 的 CPU 回调在
GPU 场景下的 gap(timeline 上 group0/group1 之间的 idle)。
