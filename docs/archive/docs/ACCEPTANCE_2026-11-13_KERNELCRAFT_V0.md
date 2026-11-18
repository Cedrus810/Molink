验收基准：`KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md`（RFC PART I V0）+ `docs/KERNELCRAFT_{ARCHITECTURE,SEMANTICS,CONSTRUCTION_PLAN,VERIFICATION_BENCHMARKS,STEP_SPEC,IR_MODEL}_V0.md` + `docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md`（已全文读完）

> **已封存(2026-11-16,按代码核实后清理;用户"完全清理")。不读、不当现状;见 `docs/archive/README.md`。**

# KERNELCRAFT V0 验收(2026-11-13,Claude,kasuga 窗口)

用户 2026-11-13:"可以 然后我们先验收 然后优化算法是吧？"

路径前缀:`<kc>` = `compiler/kernelcraft`。结论分三档:**符合 / 偏离 / 未实现**。本文的判定是 Claude 的验收结论,
不是用户决定;各"偏离/未实现"是否要补,由用户裁决。

## 1. 结论

- **03 §5 V0 Gate 六条:均有证据满足**(第 3 条在 IR 层验证,见 §3)。
- **批次 5 验收(04 §2/§3 全部条目通过)有一项未通过**:04 §2.2 要求 OpenMM CUDA 与 Reference 双跑、自身一致;
  OpenMM 8.6.1 CUDA 在 181 上无法加载、在 5090 上与 Reference 差至 6e-7(原因未查明)。正式对照只用了 Reference。
- 另有 8 处偏离、8 处未实现、2 个设计缺口,都不影响 Gate 六条的证据,但影响"全部条目通过"的字面要求(§4–§6)。

## 2. 设计要点清单(出处)

| # | 要点 | 类别 | 出处 |
|---|---|---|---|
| P1 | 状态版本 `pos@t` / `pos@t+1` 显式区分,不自动合并 | 硬约束 | RFC V0 必须实现 1;02 §1–§2 |
| P2 | 读/写/原子效应 → RAW/WAR/WAW(+ PHYSICAL)依赖 | 硬约束 | RFC V0 必须实现 2;06 §2.4 |
| P3 | Verifier:未定义读、非法覆盖、缺 force zero、依赖环、非法 inplace(+R-06…R-09) | 硬约束 | RFC V0 必须实现 3;02 §4 |
| P4 | 按依赖图发射固定预编译 CUDA kernel 的执行器 | 硬约束 | RFC V0 必须实现 4;06 §2.7 |
| P5 | Trace:DOT、JSON IR、时间线、buffer 生命期、大数组写次数 | 硬约束 | RFC V0 必须实现 5;06 §3 |
| P6 | Oracle:CPU 高精度参考 + OpenMM(仅可严格对齐子集) | 硬约束 | RFC V0 必须实现 6;04 §2 |
| P7 | 范围:单 GPU、固定 N、给定拓扑;无 PME/约束/压力耦合;VV;谐键、截断 LJ、正交 PBC;distance / coordination / RMSD | 范围 | RFC V0 范围 |
| P8 | 不用 fusion、CUDA Graph、NVRTC;kernel 离线预编译 | 明确不做 | D-3;01 A-3/A-4 |
| P9 | 单 stream、每 step 一条显式同步、执行序全序确定 | 硬约束 | D-4;01 §3 |
| P10 | 身份 = epoch + run_id,不用 hash | 硬约束 | D-5 |
| P11 | 计划层工件字节级复现、无时戳;环境指纹 | 硬约束 | D-6;06 §0、I5/I8 |
| P12 | 每条规则有负向测试 | 硬约束 | D-7;04 §3 |
| P13 | 零安装、不动生产环境;不做 git | 硬约束 | D-1/D-8;A-1 |
| P14 | Python 不进每-step 关键路径;Python 分析层 + CUDA C++ 执行器 | 硬约束 | A-5;O-2 |
| P15 | SS-1…SS-7(JSON 规范/注册表/VV 展开/force_zero 插入/能量 split_reduce 宿主端求和 + 力 atomic/LJ plain truncation/单步形态) | 已定决策 | 05 §7;ADR |
| P16 | 容差策略文件:逐项声明、不混用 abs/rel、带标定历史;报告引用版本号 | 硬约束 | 04 §2.3;02 §5.2 |
| P17 | V0 workload C0–C3、指标 p50/p95 等;基线不是加速声明 | 范围 | 04 §4/§5 |
| P18 | 运行时守卫 V0 子集:力 buffer 别名、缺清零、容量越界、异步错误安全停止 | 硬约束 | 04 §1 |
| P19 | `CUDA_ARCHITECTURES` 可配置;sm_75/86/89/120 一架构一份 | 已定决策 | A-7;用户 2026-11-13 |

## 3. 逐条对照

| # | 判定 | 证据(file:line) |
|---|---|---|
| P1 | 符合 | 实例记法 `<kc>/ir/buffers.py`;epoch 表 `<kc>/analysis/epoch_ssa.py:16`;每个 epoch 独立槽、step 内不复用,跨 step 才对换 `<kc>/backends/cuda/kernels/executor.cu:166` |
| P2 | 符合 | `<kc>/analysis/dag.py:29`(RAW/WAW/WAR/PHYSICAL、force_boundary);Kahn `dag.py:94` |
| P3 | 符合 | `<kc>/analysis/verifier/rules.py:75`(R-01)…`:228`(R-09)、`:277` verify。注:R-06 第③条(失效节点)无代码(见 U6) |
| P4 | 符合 | C++ 循环 `executor.cu:96`;发射表按 `ir["topo_order"]` `<kc>/runtime/executor.py:110`;64 粒子 200 步 GPU vs CPU 末态差 4.4e-16 nm(`tests/md/test_nve_short.py`) |
| P5 | 部分符合 | DOT/JSON `<kc>/tools/dump/`;timeline/生命期/写次数 `<kc>/runtime/trace.py:44`、`<kc>/tools/trace_print.py:9`;写次数与 IR 期望逐实例核对 `trace.py:36`,测试 `tests/md/test_nve_short.py:119`。偏离见 D4、U1 |
| P6 | 部分符合 | CPU oracle `<kc>/operators/oracle/__init__.py:49`(complex-step 验 F = −∇U);OpenMM Reference `<kc>/verification/openmm_oracle.py:67`,≤ 4.3e-15。CUDA 平台未通过(D8) |
| P7 | 符合(谐角未做) | 内建算子 `<kc>/api/operators_registry.py`;kernel `<kc>/backends/cuda/kernels/{forces,cv,rmsd,vv}.cu`。RFC 写"谐角(可选)",05 未纳入(U5) |
| P8 | 符合 | 无 graph/fusion/NVRTC 代码;`<kc>/CMakeLists.txt` 离线编译 |
| P9 | 符合(实现方式偏离 D2) | 默认流单 stream;每步 `kc_sync()` `executor.cu:143`;同步次数 = 步数 + 1(测试核对) |
| P10 | 符合 | IR 身份 `schema_version + run_id`(`<kc>/ir/step_ir.py`);全仓无 hash 用于身份/缓存 |
| P11 | 符合 | golden 字节比对 `tests/ir/test_golden.py:29/46`;验证报告两次 build 逐字节相同 `tests/verification/test_verification.py:63`;环境指纹 `<kc>/verification/env_fingerprint.py:38` |
| P12 | 符合 | NT-01…NT-09 全落网,覆盖闭环 `tests/verifier/test_injection_matrix.py:31`;批次 5 复跑 11/11 |
| P13 | 符合 | 构建产物只在 `build/kernelcraft/`;`openmm_dev` / `openmm_8.6_dev` 只读调用;未跑 git(commit 只写草稿) |
| P14 | 符合 | 多步循环在 C++(`executor.cu:96`),Python 只 lower + 一次调用(`runtime/executor.py:202`) |
| P15 | 符合(SS-5 偏离 D1) | SS-1/2/3/4/7 见批次 0–2;SS-6 由 OpenMM Reference 对照证实;SS-5 能量求和在设备端 |
| P16 | 符合(字段名偏离 D5) | `tolerance/kernelcraft-v0/base.json`(每项单一 relative、标定历史);加载 `<kc>/verification/tolerance.py`;报告引用 `kernelcraft-v0/base@0.1.0#item` |
| P17 | 部分符合 | `benchmarks/kernelcraft/run_c0c3.py`:p50/p95/均值、逻辑与实际 launch 数、逐算子 GPU 时长;未实现见 U3/U4 |
| P18 | 部分符合 | 别名:发射前区间判定 `vv.cu:63` 等,测试 `tests/kernels/test_kernels.py:150`;越界与异步错误安全停止:设备守卫 `forces.cu:20/52`、`cv.cu:11/49`、`rmsd.cu:60` + `kc_sync`,测试 `test_kernels.py:136`。运行时"缺清零"守卫无(U7);容量越界在 V0 无可越界的容量 |
| P19 | 部分符合 | 四份 .so 各只含本架构 SASS(`cuobjdump`);sm_75、sm_120 上全套通过;sm_86/89 只编译(U8) |

## 4. 偏离

| # | 内容 | 位置 | 影响 |
|---|---|---|---|
| D1 | SS-5 写"能量 step 末宿主端按算子表序求和",实现为设备端单线程按算子表序求和 | `executor.cu` `k_energy_reduce_n` | 同为固定顺序、run_to_run 确定;省每步 D2H |
| D2 | 06 §2.7 写 `cudaStreamSynchronize`,实现为 `cudaDeviceSynchronize` | `<kc>/backends/cuda/kernels/kc_runtime.cu:81` | 单 stream 下等价 |
| D3 | 03 文件表写 `runtime/executor.py`;实现把多步循环放 C++,`executor.py` 只做 lowering | `executor.cu:96`、`runtime/executor.py:77` | 按 O-2/A-5 定 |
| D4 | 06 §3.3 trace event 字段 `{run_id, step, seq, op_id, kernel_symbol, submit_t, done_t, bytes_written_probe}`;实现缺 `kernel_symbol`、`bytes_written_probe`、`run_id`,时间线只记前 `trace_steps` 步 | `runtime/trace.py:44` | 写次数改由槽级计数核对 |
| D5 | 04 §2.3 字段名 `abs_tau`/`rel_tau`;实现为 `mode` + `tau`(每项单一模式) | `tolerance/kernelcraft-v0/base.json` | 语义同"不混用",字段名不同 |
| D6 | cv_contact_bias 的 record `cv_value` 单位标成 `nm`,配位数应无量纲;R-08 单位白名单也没有无量纲项 | `<kc>/api/operators_registry.py:136`(ZCode 窗口写) | 单位标注错误 |
| D7 | 05 §3 contact 一行写"∂U/∂x_a = −k·(C − c0)·Σ…",符号是力而非梯度(同节 distance 一行正确) | `docs/KERNELCRAFT_STEP_SPEC_V0.md` §3 | 文档笔误;实现按 F = −∇U,complex-step 验证 |
| D8 | 04 §2.2 OpenMM CUDA 与 Reference 双跑须自身一致:CUDA 在 181 不能加载(PTX 版本),在 5090 上差至 6e-7 | `<kc>/verification/openmm_oracle.py`;`tolerance/…/base.json` `openmm_cuda_vs_reference` | 批次 5 验收此项未通过,原因未查明 |

## 5. 未实现

| # | 内容 | 出处 |
|---|---|---|
| U1 | trace 记录"实际消费的 epoch 对"(复核跨 step 复用链) | 06 §2.7 |
| U2 | spec 的 `execution.trace` 五个开关与 `validation`(oracle 列表、nve_steps、tolerance_policy)未被执行器/验证套件读取;harness 用固定体系 | 05 §1 |
| U3 | 每个 C0–C3 配置的"执行计划说明、DAG/trace、数值对照结论、NVE 漂移统计";基准只测时间,数值与漂移只在 64 粒子体系上做 | 04 §4 |
| U4 | GPU 显存峰值实测(只报计划分配) | 04 §5 |
| U5 | 谐角(RFC 写可选;05 未纳入) | RFC V0 范围 |
| U6 | R-06 第③条"链上失效节点"无代码(V0 无此类节点) | 02 §4.1 |
| U7 | 运行时"缺清零"守卫(只有静态 R-03) | 04 §1 |
| U8 | sm_86 / sm_89 未在对应卡上运行(机器不在 Claude 的机器表) | 用户 2026-11-13 "都编" |

## 6. 设计缺口(验收中发现)

- **G1 PBC 下原子对距离超过半盒**:P107 只查 LJ cutoff ≤ 半盒;CV 与键的原子对无任何检查。批次 5 漂移诊断显示,
  PBC 体系 H 的涨落与 dt 无关(比值 1.01),去 PBC 后恢复 4.00;推断为最小镜像翻转造成的力折点(未逐事件证实)。
- **G2 OpenMM 8.6.1 CUDA 与 Reference 不一致**:见 D8。

## 6.5 验收后已修(同日,用户:"可以")

- **D6 已修**:`<kc>/api/operators_registry.py` contact 的 record 单位改为 `dimensionless`;R-08 白名单加
  `dimensionless`(`<kc>/analysis/verifier/rules.py:23`)。contact spec 构建零诊断,record 单位为 dimensionless。
- **D7 已修**:05 §3 contact 梯度式更正为 ∂U/∂x_a = k·(C − c0)·Σ…,并注明力 F_a = −∂U/∂x_a。
- **§7 文档陈旧已修**:套件索引、01、02、04、05、06 状态行;01 A-8 与 §5 目录注释;06 §2.7 的 vv_f;
  03 重复的批次 2 小节已删;`<kc>/__init__.py` docstring。复查 `grep "零代码|待用户审|…"` 无残留。
- 修后全套:`openmm_8.6_dev` 与 `openmm_dev` 均 145 passed / 2 skipped;golden 未变。
- 其余偏离(D1–D5、D8)、未实现(U1–U8)、缺口(G1、G2)保持为已知遗留,待用户裁决。

## 7. 文档陈旧(不影响判定;已修,见 6.5)

套件索引、01、02、04、06 头部仍写"设计稿,零代码";01 A-8 仍写"开放决策";05 头部仍写"SS 待用户审";
06 §2.7 仍提已取消的 `vv_f`;03 "批次 2 · Verifier 规则书"重复两节;`<kc>/__init__.py` docstring 仍写"批次 1–2 待做"。

## 8. 测试、接口、阈值(最后看)

- 全套:`openmm_8.6_dev` 与 `openmm_dev` 下 `pytest compiler/kernelcraft/tests` 均 145 passed / 2 skipped(skip:jsonschema/yaml 或 OpenMM 版本)。
  pytest 通过不作正确性证据,上面的判定以对照数值与核对项为准。
- C ABI 版本 4(`kc_abi_version`);加载器按设备架构选库并核对编译架构与 ABI(`<kc>/backends/cuda/binding_table.py:150`)。
- 容差:所有已标定项 tau ≥ 实测最坏残差的 1e4 倍量级(测试强制 ≥ 1e3 倍);未标定项 tau 为 null、不作判定。
