# KERNELCRAFT 验证与基准(V0)

> 上游:RFC PART VI(§15–§16)、PART VIII;语义 02、施工 03。
> 原则(RFC §21 末):第一批任何工作都应让编译器的某一种决定可以被
> **单独检测、测量和否定**。
>
> 状态:已实现(批次 5/6,2026-11-13);证据 `experiments/2026-11-13_kernelcraft_v0_batch{5,6}/`,
> 验收见 `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。

## 1. 四条证据链的 V0 落地(RFC §15)

| 证据链 | V0 形态 | 归属 |
|---|---|---|
| 静态物理/IR 验证 | Verifier R-01…R-09(02 §4);单位/精度/epoch/读写冲突/PHYSICAL 边 | 批次 2 |
| 数值差分测试 | 单算子势对 analytic 力;有限差分验 `F = -∇U`(固定参数、非奇异构型);no-fuse 与(未来)fused 的身份变换对照 harness;oracle 双轨(§2) | 批次 3、5 |
| 轨迹/统计测试 | 无 thermostat/barostat 的 NVE 能量漂移:报告时长、步长、漂移估计方法与置信区间(RFC §15.3);混沌分岔 → 只比统计量,不比长轨迹逐位坐标 | 批次 5、6 |
| 运行时守卫测试 | V0 子集:force buffer 别名、缺清零、容量越界、异步错误后的安全停止与诊断;邻居/graph 守卫 V2 起 | 批次 4、5 |

## 2. Oracle 协议(双轨)

### 2.1 轨道 A:自有 CPU float64 参考

同一势定义的独立 numpy 实现(与 CUDA kernel 不共享数值代码,防"同错")。
逐算子输出能量/力/中间量;与 analytic 解析式交叉咬合(三方:解析式、
CPU oracle、GPU kernel)。

### 2.2 轨道 B:OpenMM 8.6.1 对齐子集(钉版本,D-2)

只在**严格可对齐子集**上比:谐键 + 截断 LJ + 真空/正交最小镜像 PBC,
匹配 cutoff、精度策略、PBC 约定;OpenMM 平台用 CUDA 与 Reference 双跑,
自身不一致先修协议再下结论。**对不齐的项分栏报告并注明限制,不硬比**
(RFC §16.1)。注意 OpenMM 的 fixed-point 力累积与我们的 float64 累积
数值模式不同(RFC PART IX #5),容差按"逐项相对+绝对混合策略"显式声明。

### 2.3 容差策略文件

- 路径建议 `tolerance/kernelcraft-v0/*.json`;字段:`quantity`(energy/
  force component/dUdλ…)、`abs_tau`、`rel_tau`、`stencil/calibration_history`、
  `status`。
- **绝不混用** absolute/relative(RFC §6.2);每次标定记录体系、构型、
  当时最差残差(纪律沿 HamiltonianIR ADR-003 的 stencil_history 先例)。
- 报告引用策略文件版本号,不内嵌裸数字。

## 3. 缺陷注入基线(D-7:每条规则必须有负向测试)

| ID | 注入项 | 期望捕获 |
|---|---|---|
| NT-01 | 删除 force zero 节点 | R-03(KC-E003) |
| NT-02 | 复用上一 step 的力但坐标已更新 | R-06(KC-E006) |
| NT-03 | 两个 epoch 的同名 buffer 被强制同址且旧版仍被读 | R-02(KC-E002) |
| NT-04 | 读从未写过的 `(name, epoch)` | R-01(KC-E001) |
| NT-05 | 输入输出同址的非 elementwise 别名 | R-05(KC-E005) |
| NT-06 | 同一 buffer 混用 atomic 与 split_reduce | R-07(KC-E007) |
| NT-07 | observer 偷写力 | R-09(KC-E009) |
| NT-08 | dtype/单位与 L0 contract 不符 | R-08(KC-E008) |
| NT-09 | 人为引入环(含 PHYSICAL 边成环) | R-04(KC-E004) |

验收标准:全数落网、规则号正确、合法 spec 零误报(03 批次 2)。
体例沿 HamiltonianIR `tests/defect_injection/` 的成熟做法。

**注入层级说明(2026-11-12 细化)**:NT-01…NT-09 在 **IR 层构造**(注入器
直接产/改 StepIR,见 06 §6)——NT-03/NT-05 这类违规在合法 spec 中本就
不可表达,不能靠"写坏 spec"触发;spec 层的负向用例(NT-P 表)由批次 0
单独覆盖(05 §5.2)。两层合起来构成 D-7 的完整闭环。逐条判定算法、诊断
模板与防误报合法形态见 02 §4.1。

## 4. V0 workload(RFC §21 Minimal Vertical Slice)

1k–10k 粒子可控体系:谐键 + 截断 LJ + Velocity Verlet;配置矩阵:

| 配置 | 内容 | 目的 |
|---|---|---|
| C0 | 无 CV | 纯基线 |
| C1 | distance CV + harmonic bias(含解析梯度) | 单 CV 边际 |
| C2 | C1 + coordination number smooth bias | 多 CV 复用坐标 gather |
| C3 | C2 + RMSD 观测(不施 bias) | 不可全融合的对照,验证其保留独立归约阶段 |

每配置记录:完整执行计划说明(为什么这样排)、DAG/trace、数值对照结论、
NVE 漂移统计。**V0 无 fusion/graph,因此 C0–C3 的性能数字只作基线建档,
不作任何加速主张**(差异只来自 CV 本身的计算量)。

## 5. 指标与报告(RFC §16.3 的 V0 子集)

- step latency:p50/p95 + 长时间均值;单配置 ≥ 多独立重复,报离散性。
- launch 数、每 kernel GPU 时长(有 profiler 时)、GPU memory peak。
- 正确性:energy/force 误差、NVE 漂移(含方法与置信区间)。
- 环境记录:GPU 型号、驱动、CUDA、OpenMM 版本、时钟条件;环境指纹
  脚本产出 manifest(沿 HamiltonianIR `env_fingerprint.py` 做法,移植)。
- 报告形态:机器可读 JSON(无时间戳、字节级可复现,D-6)+ 人工摘要;
  证据按本仓惯例落 `experiments/<日期>_kernelcraft_v0_*/`(RESULTS.md
  体例:脚本入库、大产物留本地,.gitignore 已有先例)。确定性分层
  (计划层字节级复现、执行层统计复现)见 06 §0。
- **红线**:所有性能数字来自实测;RFC §14 的 Plan Explain 字段
  (`...` 占位)在实测前保持留空,不编造。

## 6. 与 MOLINK bench 矩阵的关系

| MOLINK 变体(bench/run.py) | RFC 基线 | 关系 |
|---|---|---|
| M(reference) | — | MOLINK 侧参考,不跨用 |
| A / A2(TorchForce / MM+MLP) | — | 模块接入税研究,属 MOLINK |
| B(CUDA Graphs) | B2 | **同一问题两处测**:MOLINK 测模块级 replay 收益;KERNELCRAFT V1 测 step 内 graph+fusion 叠加。V0 不测 |
| C/D/E(待定) | B3–B6 | KERNELCRAFT V1+ 的 fusion/planner 结果以自己的 harness 产出,**不借用 MOLINK 数字**,反之亦然;如需并排比较,两边同机同 workload 重跑 |

纪律:两套 harness 各自的报告不互相引用数字;跨套件比较必须声明
workload 与硬件完全一致并同场重跑(RFC §16.1 公平对照纪律)。
