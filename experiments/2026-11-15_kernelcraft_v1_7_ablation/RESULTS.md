# KERNELCRAFT V1-7:消融(B1–B5)与 V1 验收对照(2026-11-15)

用户:"跑"(2026-11-15,先对"要我开始准备 V1-7 吗?",看到计划表后再次"跑")。计划 `docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-7。

## 做了什么

- `benchmarks/kernelcraft/ablation.py`:每个负载内 B1–B5 **交错运行**,第 r 次重复把顺序轮转 r 位;每次运行前采样 GPU 时钟 / 温度 / 功耗
  (V1-4 在 181 上见过按运行顺序的单调漂移)。融合一律用 V1-6 cost model 的选择(= 编译器实际产出)。
  - B1 unfused 普通发射 | B2 unfused + CUDA Graph | B3 融合 | B4 融合 + Graph | B5 融合 + Graph + memory planner
  - 负载:K0/K2/K8/K32 × N 1000/4096;负对照(RFC W5)S256(1 个 256×256 contact + 15 个 8×8)、L256(只有 1 个 256×256)。
  - `run_c0c3.spec_for` 加 `S<G>` / `L<G>` 配置。
- `run_v17.sh`(两台同一脚本);fulda 由本地 `fulda_when_free.sh` 等 GPU 上的其他进程(PID 1124454,非本窗口)结束后自动启动(17:43,`fulda_wait.log`)。
- 汇总 `report_v17.py` → `summary_181-2080ti.md`、`summary_fulda-5090.md`、`summary.json`。
- 每次运行预热 200 步、计 2000 步、3 次重复;常数表 `../2026-11-15_kernelcraft_v1_6_cost/consts_{181,fulda}_pw.json`。

## 结果(p50 ms,3 次重复中位数;完整表见 summary_*.md)

| 负载 | 机器 | B1 | B2 graph | B3 融合 | B4 融合+graph | B5 +planner | B4/B1 |
|---|---|---|---|---|---|---|---|
| K32 N=1000 | 2080 Ti | 0.655 | 0.626 | 0.317 | 0.312 | 0.311 | 2.10× |
| | 5090 | 0.357 | 0.345 | 0.130 | 0.128 | 0.128 | 2.78× |
| K8 N=1000 | 2080 Ti | 0.384 | 0.372 | 0.311 | 0.306 | 0.306 | 1.25× |
| | 5090 | 0.175 | 0.171 | 0.127 | 0.126 | 0.126 | 1.39× |
| K32 N=4096 | 2080 Ti | 3.593 | 3.564 | 3.245 | 3.240 | 3.240 | 1.11× |
| | 5090 | 1.316 | 1.304 | 1.089 | 1.088 | 1.088 | 1.21× |
| K0 N=1000 / 4096 | 两台 | — | — | — | — | — | 1.00–1.02× |
| S256 N=4096(负对照) | 2080 Ti | 0.533 | 0.510 | 0.238 | 0.233 | 0.232 | 2.29× |
| | 5090 | 0.296 | 0.287 | 0.146 | 0.144 | **0.153** | 2.05× |
| L256 N=4096(负对照) | 2080 Ti | 0.239 | 0.234 | 0.237 | 0.232 | 0.233 | 1.03× |
| | 5090 | 0.102 | 0.100 | 0.101 | 0.099 | 0.102 | 1.02× |

- 重复间 p50 最大离散:181 ≤ 1.5 %,fulda ≤ 0.3 %(S256 的 B5 3.9 %)。GPU 状态:181 SM 1920–1980 MHz、37–65 °C;fulda 2902–2917 MHz、47–52 °C。
  交错之后,181 上 V1-4 见过的"按运行顺序变慢约 3 %"没有再出现(K0 N=4096 五个变体 3.144–3.174)。
- **分开各自的作用**:
  - Graph(B2/B1)1.00–1.05×;叠在融合上(B4/B3)1.00–1.02×。每步一次同步时,graph 只省 CPU 发射开销。
  - 融合(B3/B1)是主要收益:K32 N=1000 2.07× / 2.75×,S256 2.24× / 2.04×;随 LJ 占比上升而变小(N=4096 1.11× / 1.21×)。
    每步 kernel 91 → 12(K32)、73 → 11(S256)。
  - Memory planner(B5/B4):速度在 181 上无差别(±0.3 %);**fulda 上 S256 慢 2–6 %(3 次:0.147 / 0.153 / 0.153 vs B4 0.144)、L256 慢 3 %**,
    K 系列无差别。只在 5090、只在含大 contact 的负载上出现,**原因未核实**(推测是 arena 布局:小块按 16 B 对齐紧挨在一起,
    与正在 atomic 累加的 buffer 落在同一缓存行)。显存:分配字节 −27 %(N=1000:216 → 157 kB)/ −28 %(N=4096:885 → 640 kB)/ −18 %(S256);
    实测显存的降幅见 V1-5(N=110592 34 → 18 MiB;本批规模低于驱动页粒度)。
  - 负对照:L256 只有一个大 contact,cost model 不融合它(B3 ≈ B1);S256 拒绝单 block、用三段批量,收益来自 15 个小 contact 合批。
- **一次性成本与摊销(RFC V1 验收:编译时间计入)**:K32 N=1000 一次编译 = build_step_ir 4 ms + 融合候选与 cost 选择 273 ms(2080 Ti 机器上;
  fulda 97 ms;16 成员 beam 搜索占绝大部分)+ lowering 2 ms + graph 捕获 / 实例化 0.11 ms;B4 每步省 0.343 ms(2080 Ti)/ 0.229 ms(5090)
  → **约 810 步 / 445 步后回本**。cost model 标定(microbench)每台机器一次,数秒,不计入单次编译。首步墙钟 B4 与稳态相同
  (K32 N=1000:0.31 ms),没有额外 warm-up 尖峰。
- 末态 record 与 B1 的最大相对差:K 系列 ≤ 4.5e-11;S256 / L256 1e-5 / 1e-6——2200 步长轨迹的混沌分叉(含强 contact bias),
  不是计划错误;逐位 / 容差级的身份变换由 `tests/md/test_{fused,graph,memory,cost}_identity.py` 覆盖。

## 未能采集

- **DRAM 字节(ncu)**:181 与 fulda 都报 `ERR_NVGPUCTRPERM`(无 GPU 性能计数器权限,需管理员设置 `NVreg_RestrictProfilingPermission=0`)。
  不用模型估值替代。fulda 的 ncu 探测中被测程序退出时另报 `free(): invalid pointer`(`ncu_fulda_K32_N1000_B*.csv`),是否由 ncu 注入引起未核实;
  不挂 ncu 时同一代码在消融里运行 150 次无异常。
- **寄存器 / spill**:只有模板 kernel 与空 kernel 能经 `kc_kernel_info` 读到(V1-6:14–66 寄存器 / 线程、全部无 spill);
  B1 的 unfused kernel(forces.cu / cv.cu / vv.cu / rmsd.cu)没有接入该查询。

## V1 验收对照(RFC PART I V1 + §16 / §17 最小实验单元)

| RFC 要求 | 判定 | 证据 |
|---|---|---|
| 不同 CV 组合生成不同执行计划,而不是几套手写方案 | 符合 | cost model 对 K0 / K2 / K8·K32 / S256 / L256 给出不同组划分与 lowering(本文"融合组"列;V1-6 单元测试 `test_different_compositions_different_plans`) |
| 基础物理测试通过;数值偏差随每种优化可归因 | 符合 | 每种优化单独有身份变换 gate 与容差条目:模板(V1-1)、融合(V1-3、V1-6 单 block)、graph(V1-4)、内存计划(V1-5);全套 287 passed / 2 skipped(两台) |
| 编译时间和 warm-up 计入收益,不只看稳态 | 符合 | 上节:各阶段编译耗时、回本步数、首步墙钟 |
| 比较 unfused / Graph only / fusion only / graph+fusion / +memory planning | 符合 | 本文 B1–B5,两台、交错、3 次重复 |
| 报 kernel 数、DRAM bytes、寄存器、spill、p50/p95、显存峰值、正确性 | 部分 | kernel 数、graph 节点、p50/p95、分配字节、正确性齐;DRAM bytes 无权限未采;寄存器 / spill 只覆盖模板 kernel;显存实测只在 V1-5 的大 N 上 |
| 必须有负例:融合更差,cost model 保留 kernel 边界 | 符合 | V1-6:单 block 融合在大 contact 上慢 18–56×,两台 cost model 都拒绝;L256 保持 unfused |
| 与"仅用 CUDA Graph"区分 | 符合 | B2/B1 1.00–1.05× vs B3/B1 最高 2.75×(两台一致) |

## 遗留

- fulda 上 B5(memory planner)在 S256 / L256 慢 2–6 %,原因未查。
- DRAM 字节需要管理员开 GPU 性能计数器权限。
- unfused kernel 的寄存器 / spill 未接入查询。
- 消融只覆盖 sm_75 与 sm_120;sm_86 / sm_89 只编译未上卡。
