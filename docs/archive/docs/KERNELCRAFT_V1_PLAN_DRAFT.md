# KERNELCRAFT V1 优化计划(草案)

> **已封存(2026-11-16,用户"你清理清理 我叫你清理文档")。不读、不当现状;见 `docs/archive/README.md`。**

> 状态:**已执行完毕**(V1-0…V1-7,2026-11-14/15,用户逐批说"可以" / "跑";§3 用户定方案 B)。原状态行"草案,待用户审"已过时(2026-11-16 标注)。
> 依据:RFC `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` PART I V1、PART III §3–§6、§16、§17(Paper A)、§21;
> V0 验收 `docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`;V0 基线 `experiments/2026-11-13_kernelcraft_v0_batch6/RESULTS.md`。

## 0. 用户原话(2026-11-13)

- "可以 然后我们先验收 然后优化算法是吧？"
- "可以"(对"要我先写这份 V1 优化计划给你审吗？")

## 1. V1 要证明什么(RFC V1 原文要点)

- 研究目标:自动组合多个小型 GPU 算子,降低 kernel launch 和全局内存往返,**并与仅用 CUDA Graph 的方案区分**。
- 必须有一个**负例**:融合使性能变差(如寄存器溢出),cost model 选择保留 kernel 边界。
- 验收:不同 CV 组合生成不同计划(不是几套手写方案);基础物理测试通过;数值偏差随每种优化可归因;
  编译时间与 warm-up 计入收益(不只看 steady-state)。

## 2. V0 基线数据对 V1 的含义(实测,批次 6)

- 当前一步的时间几乎全在 `lj_cutoff`:181 C3 N=10648 单步 31.3 ms 中 LJ 30.4 ms;N=1000 时 4.6 ms 中 LJ 3.7 ms。
  CV 类算子每个 0.004–0.06 ms,RMSD 观测约 0.7 ms。
- 后果:在现有 workload 上,V1 的 fusion / Graph 即使把所有小算子合并,对步长的影响也被 LJ 淹没,
  **消融实验分不出效果**。RFC 的最小实验单元本来就要求"基础体系 + 0、2、8、32 个 GPU-local CV",
  需要一个 CV 与小算子占比不可忽略的 workload。

## 3. 第一个要用户定的问题:B1 基线冻结成什么

RFC §16.1 的 B1 = "KERNELCRAFT unfused, ordinary launches"。两种做法:

| 方案 | 做法 | 好处 | 代价 |
|---|---|---|---|
| A. 冻结现状 | 当前 V0 kernel(ABI 4)原样作 B1 | 不改已验收的东西 | LJ 一线程一粒子、N 小时 GPU 占不满;消融对照被 LJ 主导 |
| B. 先做 V0.1 | 只改 LJ kernel 的线程映射(不改数学形式、不融合),复用批次 3/5 的对照重新过一遍数值验收,再冻结为 B1 | 基线本身合理,V1 收益不被"基线写得差"放大 | 多一轮 kernel 改动与验证;改完仍是 O(N²) |

Claude 倾向 B(理由:RFC §16.1 要求公平对照,"基线写得差"会让任何优化看起来都有效)。

**用户决定(2026-11-13):"B"。** → V0.1:只改 LJ kernel 线程映射(一 warp 一粒子,lane 分摊 j,
固定顺序 warp shuffle 归约),数学形式与 05 §3 不变、不融合;重跑批次 3 单算子对照与批次 5 验证套件,
通过后冻结为 B1。

**V0.1 已完成(2026-11-13)**:数值重新验收通过(判定 55/55、注入 11/11、计划层报告与 V0 逐字节相同);
冒烟 2080 Ti C0 p50 3.86 → 0.43 ms(N=1000)、32.9 → 18.6 ms(N=10648)。证据
`experiments/2026-11-13_kernelcraft_v0_1_lj/RESULTS.md`。正式 B1 基线测量属 V1-0,未做。
另发现:PBC 全体系上块均值漂移 CI 不可靠(三个实现给出符号相反的"显著"斜率),见该 RESULTS。

## 4. 批次(草案)

每批"验收先行",沿 V0 体例;D-1(零安装)、D-6(计划层字节级复现)、D-7(每条规则负向测试)继续有效。

| 批次 | 内容 | 验收 | 需 GPU |
|---|---|---|---|
| V1-0 | 基线冻结(按 §3 决定);V0 遗留取舍(§6);基准扩展:CV 数 0/2/8/32 的 workload 生成器;确认 ncu/nsys 在 181、fulda 可用 | 冻结版本记录;新 workload 在 B1 上跑通 | 是 |
| V1-1 | Kernel lowering:预编译模板实例化(RFC V1 两种 lowering 之一);先覆盖 CV 族(distance/contact 共享坐标 gather)与 VV 逐元素段 | 实例化 kernel 与对应 unfused kernel 逐项数值一致(容差策略新条目) | 是 |
| V1-2 | Fusion 候选生成 + 合法性:F1 逐元素、F2 共享 gather、F5 归约感知(能量 partial + 动能 + 边界归约);合法性复用 Verifier 效应模型(RFC §3.2 第 1 条),加 `no_fuse/no_reorder/deterministic` 约束 | 非法融合(跨 PHYSICAL 边、跨全局归约边界如 RMSD)被拒并给出规则号;负向测试 | 否 |
| V1-3 | 数值身份变换 gate:fused vs unfused 逐项比较能量/力/中间量(02 §5.3,V0 已留 harness 位) | 每种融合的偏差可归因、在容差内 | 是 |
| V1-4 | CUDA Graph 执行器:静态捕获/实例化/replay;graph update 与重建分开;可独立开关 | Graph on/off 数值一致;trace 仍能对上 | 是 |
| V1-5 | Memory planner:liveness → arena 分配、对齐、别名合法性;Graph 需要的稳定地址;R-02 换成 liveness 版判定 | 复用不越权(负向注入);显存峰值下降有实测 | 是 |
| V1-6 | Cost model v1:launch 成本、DRAM 流量、寄存器/共享内存压力、占用率的简化估计;greedy 两两合并 + beam;**负例**:构造寄存器溢出使融合变慢,模型选择不融合 | 负例被正确拒绝;不同 CV 组合产生不同计划 | 是 |
| V1-7 | 消融与证据:B1 unfused / B2 Graph only / B3 fusion only / B4 Graph+fusion / B5 +planner × (N, CV 数) × (2080 Ti, 5090);报 kernel 数、DRAM bytes、寄存器、spill、p50/p95、显存峰值、编译与 warm-up 时间、正确性 | RFC V1 验收三条;报告可复现 | 是 |

**V1-0 已完成(2026-11-14)**:B1 冻结 = V0.1 kernel + ABI 5(energy partial 连续块,分量不限 10 个);
U2 按 spec 驱动(`<kc>/runtime/session.py`);CV 扫描 K0/K2/K8/K32;正式 B1 基线 181 2080 Ti 与 fulda 5090 各 20 组,
证据 `experiments/2026-11-14_kernelcraft_v1_0_baseline/RESULTS.md`。K32 N=1000 时 CV 类算子占单步 GPU 时长 58 %(2080 Ti)/
72 %(5090)——V1 优化有可测空间。

**V1-1 已完成(2026-11-14,181 2080 Ti)**:模板 `<kc>/backends/cuda/kernels/templates.{cuh,cu}`(批量 distance/contact、
VV kick∘drift 链)、lowering 表 `<kc>/lowering/templates.py`(未命中回退 unfused)、ABI 6;能量/record/逐元素输出与 B1
逐位相同,力 ≤ 3.3e-16;容差 `tolerance/kernelcraft-v1/base.json`。证据 `experiments/2026-11-14_kernelcraft_v1_1_templates/RESULTS.md`。
5090(sm_120)全套 154 passed / 2 skipped(2026-11-14 补跑)。

**V1-2 已完成(2026-11-14)**:`<kc>/analysis/fusion.py`(batch / chain 候选,规则 FL-1 PHYSICAL 次序、FL-2 全局归约边界、
FL-3 收缩无环、FL-4 用户约束 no_fuse/no_reorder/deterministic,诊断 KC-F00x;lowering 查 V1-1 表,未命中回退);
`tests/fusion` 13 个(每条规则有负向)。证据 `experiments/2026-11-14_kernelcraft_v1_2_fusion/RESULTS.md`。

**V1-3 已完成(2026-11-14)**:执行器融合 op 码(ABI 7)、组收缩拓扑序、trace 逐实例对账、身份变换 gate(fused vs B1 ≤ 2.7e-15,
含逐算子能量分量);测速(B3 fusion only):K32 N=1000 2080 Ti 0.658 → 0.333 ms(1.98×)、5090 0.357 → 0.132 ms(2.69×),
每步 kernel 91 → 14;N=4096 1.10× / 1.20×。证据 `experiments/2026-11-14_kernelcraft_v1_3_fused/RESULTS.md`。

**V1-4 已完成(2026-11-15)**:发射 stream 可切换 + 执行器 graph 模式(C ABI 8):按槽对换相位(P = 2)每相位捕获一张 graph,
`instantiate`(每相位一个 exec)与 `update`(单 exec + `cudaGraphExecUpdate`)两条路径分开、可开关;每步仍 `kc_sync()`(D-4)。
graph vs 普通发射:B1 计划逐位相同、融合 32cv ≤ 1.3e-16;每图节点数 = 计划 kernel 数;守卫在 replay 中照常报错;
181 与 fulda 全套 213 passed / 2 skipped。测速 K32 N=1000 相对 B1:graph 1.03× / 1.03×、融合 1.99× / 2.69×、融合+graph
2.02× / 2.73×(2080 Ti / 5090);update 路径无收益;181 N=4096 有按运行顺序的漂移(≤ 3 %,fulda 无,原因未核实)。
证据 `experiments/2026-11-15_kernelcraft_v1_4_graph/RESULTS.md`。

**V1-5 已完成(2026-11-15,181)**:`<kc>/lowering/memory.py`——在实际发射表(融合后)上算两阶段存活区间,贪心分配 arena,
独立复核 `verify()`(R-02 arena 版,KC-E002;执行器只跑复核通过的计划);IR 层 R-02 改为 liveness 版(`epochs_share_storage`,
NT-03b);合并 forces、velocities 两对 @t/@t+1,positions 不合并;C ABI 9(`kc_mem_info`)。planned vs 逐槽分配逐位相同
(融合 32cv 末态 5.3e-17);负向注入全报 KC-E002;全套 274 passed / 2 skipped。显存(U4,单独进程实测):N=110592 34 → 18 MiB、
请求字节 −28 %;N ≤ 4096 低于页粒度、量不出。B5 vs B4 冒烟差 ≤ 0.7 %。fulda:全套测试在 V1-6 时跑过(含 V1-5 测试),显存实测未在 fulda 上做。
证据 `experiments/2026-11-15_kernelcraft_v1_5_memory/RESULTS.md`。

**V1-6 已完成(2026-11-15)**:负例取 RFC F5 的 contact 单 block 融合(新模板 `kc_tpl_contact_block`,ABI 10)——小 CV 更快,
大 CV 串行化后慢 18–56×;`<kc>/analysis/cost.py`:microbench 多点分段线性标定 `max(t_launch, T_k(w))`、kernel 资源读自二进制(无 spill)、
greedy 两两合并 + beam 选子组与 lowering、决定写进计划。正式验证(181 与 fulda 各 3 次重复):cost model 计划 ÷ 实测最快 ≤ 1.003(12 组);
两台都拒绝负例、单个大 contact 保持 unfused;四种组合四种计划;K 系列预测增量 ±5 %。第一轮(两点直线)在 fulda 上对小 contact 选错 ≈ 2 %,
已改为分段线性并重验。全套 287 passed / 2 skipped(两台)。证据 `experiments/2026-11-15_kernelcraft_v1_6_cost/RESULTS.md`。

**V1-7 已完成(2026-11-15)**:`benchmarks/kernelcraft/ablation.py`,B1–B5 交错 × K0–K32 × N 1000/4096 + 负对照 S256 / L256,两台各 3 次重复。
K32 N=1000 B4/B1 2.10×(2080 Ti)/ 2.78×(5090);graph 单独 1.00–1.05×,融合是主要收益;memory planner 速度无差别,
但 fulda 上 S256 / L256 慢 2–6 %(原因未查);分配字节 −18…−28 %;K32 一次编译约 0.28 s / 0.10 s,约 810 / 445 步回本。
DRAM 字节两台都无计数器权限未采;寄存器 / spill 只覆盖模板 kernel。V1 验收对照见证据文件。
证据 `experiments/2026-11-15_kernelcraft_v1_7_ablation/RESULTS.md`。**V1(V1-0…V1-7)全部批次完成。**

## 5. 环境前提

- ncu / nsys:**已查(2026-11-14)**,181(`/usr/bin/ncu`、`/usr/bin/nsys`)与 fulda(`/usr/local/cuda/bin/ncu`、
  `/usr/local/bin/nsys`)都有;性能计数器权限未试。
- NVRTC:181 有 `/opt/cuda/lib64/libnvrtc.so.13`(CUDA 13.4);RFC V1 写"NVRTC JIT(CUDA 12.9 接口)"。是否在 V1 做 NVRTC 待定(§7)。
- sm_86 / sm_89 机器的登录方式(不在 Claude 的机器表)。

## 6. V0 遗留:进 V1 前要不要处理(逐项待用户定)

来自验收报告:D8/G2 OpenMM CUDA 不一致;G1 PBC 半盒检查;U1 epoch 对 trace;U2 spec 开关未读取;
U3 C0–C3 逐配置数值/漂移;U4 显存峰值实测(V1-5 会做);U7 运行时缺清零守卫。
Claude 的看法:U4 并入 V1-5;U2 在 V1-0 顺手做(基准要按 spec 驱动);其余与 V1 目标无直接依赖,可后置。

**用户决定(2026-11-14):"可以做了"**(对上述建议,含新增的"PBC 全体系上块均值漂移 CI 不可靠"一并后置)。
→ U4 并入 V1-5;U2 在 V1-0 做;D8/G2(OpenMM CUDA)、G1(半盒检查)、U1、U3、U7、漂移估计方法后置。

## 7. 待用户定的问题(按先后,一次问一个)

1. B1 基线:方案 A 还是 B(§3)。
2. V0 遗留取舍(§6)。
3. V1 是否做 NVRTC,还是先只做模板实例化。
4. V1-7 是否加 3080/3090/4080/4090(需要登录方式)。

## 8. V1 明确不做(RFC §20 与 V2 范围)

邻居表、约束、PME、多 step 变体与 graph family 切换(V2);autotuner 多目标、插件 ABI(V3);多 GPU(V4);
不宣称 CUDA Graph/fusion/NVRTC 是新发明;不默认 fast-math;不拿不同物理设置的 ns/day 作排名。

## 未确认(Claude 推断)

- §2"消融分不出效果"是由 batch 6 的逐算子时长推出的,未用新 workload 实测。
- §3 倾向方案 B、§6 的分配建议,都是 Claude 的看法。
- §4 的批次划分与顺序是 Claude 按 RFC V1 能力清单排的;RFC 本身未规定 V1 内部顺序。
