# 当前实现架构

> 更新：2026-11-13。本文描述已实现代码；目标架构和后续 Gate 见
> [整体设计](PROJECT_DESIGN.md)。当前可执行契约见 [semantics.md](semantics.md)。

## 1. 原生模型执行路径

```text
YAML/JSON
    |
PhysicalSystemDoc：frozen pydantic、extra=forbid
    |
PhysicalSystem：canonical 单位、粒子 ID/索引和绑定的能量项
    |
    +--> NumPyReferenceInterpreter
    +--> OpenMMBackend（逐对 CustomBondForce）
    +--> JAXBackend（jax.numpy / grad / JIT）
    +--> build_mir --> execute_mir
    |
EnergyReport：逐项能量/力/λ 导数
    |
ValidationRule --> CheckOutcome --> 证据报告
```

物理范围：harmonic bond、无 cutoff LJ、直接 Coulomb、线性端点能量混合、
真空与正交最小镜像 PBC。原生模型的多后端支持不覆盖插件求值。

`mir/graph.py` 构建 PairKernelNode、LambdaMixNode、AccumulateNode。
`mir/execute.py` 已能按图求值，但数值 kernel 复用 `numpy_ref.kernels`。
独立物理对照由 `tests/oracle.py` 等提供。

`passes/` 执行前提条件检查、变换、逐项能量/力/dU/dλ 数值门，并记录
provenance 与等价性证据类别。现有 pass 主要是受限规范化/消除类变换。

## 2. 插件准入与参考求值

```text
PluginDoc + PhysicalSystemDoc + 坐标/参数
    |
schema 检查 --> 静态检查 --> 黑盒行为 oracle
    |                         |
    +-------------------------+
    |
AdmissionReport：admitted/rejected、错误码、声明/体系哈希、实测指标
    |
evaluate_with_plugins（仅 NumPy）
    |
核对准入与当前声明/体系 --> 移除 displaced 原生项
    |
原生参考求值 + 插件按名求值/累加 --> PluginEvaluation
```

主要入口：`plugins/schema.py`、`static_checks.py`、`oracle.py`、
`admission.py`、`evaluation.py`；CLI 为 `admit` 与 `evaluate --plugin`。

- 仅支持 `energy_term`；callable 为 `fn(positions, box, params, lambdas)`。
- oracle 检查有限性、确定性、适用的梯度、平移和最小镜像性质。
- 静态静电检查针对插件与原生 Coulomb 项重叠；完整插件间物理审计待扩展。
- displacement 为原生项整体替换；多个插件争用同一 displacement 会被拒绝。
- observable 只报告；dynamics 与 reweighting 都进入当前总能量/总力。
  尚无独立采样势/目标势输出与积分器消费路径。
- 准入时效门比较声明与体系哈希；完整实现、权重、实参和依赖身份待接入。
- oracle 在进程内执行；没有沙箱隔离。

准入和行为检查的适用范围见 [ADR 004](adr/ADR-004-plugin-admission-protocol.md)。

## 3. 缓存、测量与平台

- `runtime/profiler.py`：参考路径逐项计时和 driver 开销。
- `runtime/autotuner.py`：在有限候选中先验正确性再计时；缓存命中对当前状态
  重新验门；拒绝候选与 NumPy 回退有记录。
- `backends/jax/cache.py`：编译身份、进程缓存与磁盘元数据；AOT 产物序列化
  按运行环境探测。磁盘 key 命中后重编译与恢复实际编译产物分别报告。
- 规范模型、NumPy 参考和 JAX 使用 float64；OpenMM Reference/CPU 声明
  float64，CUDA/OpenCL 路径声明 mixed。GPU 可用性与数值对照按设备实测。
- 现有 benchmark 是小体系测量基础设施，未形成生产规模性能主张。

细节与公平比较要求见 [benchmarks.md](benchmarks.md)。

## 4. 身份、报告与独立对照

1. HIR pydantic 模型导出 JSON Schema；漂移由 `export_schema.py --check` 检查。
2. 粒子按 ID 排序对应坐标行序；pair 规范化、去重，单位在边界转换。
3. 用户可见错误带稳定错误码，定义见 `semantics.md` §5。
4. 验证规则显式报告适用性；需要解释器的规则在结构检查通过后执行。
5. 固定输入/环境的确定性报告不含时间戳；哈希标识输入或工件，数值正确性
   由具体检查和独立对照提供证据。
6. `system_fingerprint` 覆盖原生模型被后端捕获的物理数据；插件身份完整性
   仍有 §2 所列边界。

证据生成和独立 oracle 入口见 [testing-and-evidence.md](testing-and-evidence.md)。

## 5. 实验边界与未实现内容

[MOLINK 边界探针](../experiments/2026-11-13_molink_boundary_probe/FINDINGS.md)
已演示声明准入、替换对照、合并求值、契约导出和 mock 消费。工件版本
`0.1-probe`；正式接口与最终调度分工尚未确定，当前无真实 MOLINK 集成。

尚未实现：

- 插件在 OpenMM/JAX 上的执行与真实算法的完整后端接入。
- 通用 LIR、kernel fusion 和自研 CUDA/Triton 生成路径。
- 积分器、恒温器、轨迹及相应系综/采样验证。
- 插件 dU/dλ 契约、外部状态和通用参数/电荷提供者类型。
- 插件派生参数量纲策略；当前只支持六种规范量纲。
- 完整的插件间物理组合审计、实现/权重/依赖失效和生命周期治理。

下一步以 [整体设计的 Gate](PROJECT_DESIGN.md#10-后续实施顺序与-gate) 为准。
