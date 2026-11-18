# Benchmarks

> WP6 性能基础设施。**红线(研究计划规则 9):语义等价与公平基准建立之前,
> 本目录任何数字不得被引用为性能结论。**

## 1. 现状与边界

- `benchmarks/run_benchmarks.py`:n ∈ {4, 8, 16} 的随机 PBC 体系上对
  numpy_ref / openmm(CPU)/ jax(eager)各计时(warmup 剔除、30 次中位数 + IQR)。
- 输出 `benchmarks/results/latest.json`(无时间戳、含环境指纹)。
- 明示声明:这些体系远低于有意义的 MD 规模,数字只证明**测量管线工作**;
  实测中 OpenMM/JAX 的固定开销主导是预期行为,不构成任何"谁快谁慢"的证据。

## 2. 公平对照协议(计划 §6.3,任何未来性能声明的前置条件)

1. 比较**前**先过同语义 fingerprint(capability matrix + parity 全过);
2. 固定物理模型/粒子数/密度/盒/exclusions/精度;标明硬件、driver、后端版本;
3. warmup/JIT compile 单独记账;统计重复次数与误差条(中位数+IQR);
4. 区分"只算能量""能量+力""多副本吞吐",不得混用;
5. 保留变慢与失效结果;验证失败 → 结果标记**不可比较**。

## 3. Autotuner(`src/hamiltonianir/runtime/autotuner.py`)

- 搜索空间(当前):numpy_ref、openmm/{CPU,Reference}、jax/{eager,jit}。
- 每个候选**先过正确性门**(`tolerance_policies/autotune_gate_v1.json`,
  vs NumPy 参考)再计时;门拒的候选无论多快都不入选。
- 决策按 §8.1 式 key(IR 指纹+形状+环境+候选表)落盘
  `cache/autotune/decisions.json`;同条件重跑 → 命中缓存、决策复现
  (测试锁定)。
- 全部候选被拒时无条件回退 `numpy_ref` 并记录 `fallback_used: true`。

## 4. Profiler(`src/hamiltonianir/runtime/profiler.py`)

`ReferenceProfiler` 逐 term 计时(映射 MIR 节点名)+ driver 开销;
只测本仓库代码。用法:

```python
from hamiltonianir.runtime.profiler import ReferenceProfiler
result = ReferenceProfiler(system).profile(positions, lambdas, repeats=30)
result.to_json_dict()  # per_term_seconds / driver_overhead_seconds / mir_nodes
```

## 5. JAX 编译缓存

`backends/jax/cache.py`:key = IR 指纹 + pass 配置 + jax 版本 + 环境指纹 +
形状 + float64(计划 §8.1)。落盘 `cache/jax_compile/<key>.json`。
AOT artifact 序列化(真正的跨进程复用)依赖 flatbuffers,运行时探测、
可用才启用;当前环境只读装不了 → 如实记录 `aot_serialization: false`,
新进程 key 命中走 `key_hit_recompiled` 并计数。
