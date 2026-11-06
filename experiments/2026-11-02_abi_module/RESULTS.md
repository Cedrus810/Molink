# 实验：openmm-ES 的 φ/ψ C ABI 模块经 MOLINKForce 端到端运行（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.9。脚本 `run_abi.sh`，PID 417504（`pids.txt`），运行目录 `runs/20261102T191917/`，
构建 `projects/openmm-kokkos/build/abi-20261102T191917/`。19:19 启动，19:32 结束，`exit=0`。无 shim。
模块：`/home/ruigengji/openmm-ES/experiments/2026-11-02_molink_abi_torsion/libost_torsion_umbrella.so`（原地 dlopen，只读；时间戳见 `run.txt`）。

## 用户原话（2026-11-02）

- "cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"
- 对"要我写通用 C ABI 装载器的设计稿给你审吗？"答："你实验一下"

## 做了什么（实验性，不是定稿设计）

- 新后端 `MOLINKForce("abi.module")`：和 `abi.tool_s` 是同一实现（gather → 模块 → scatter，OpenMM context 内），换成通用缓冲区名
  `positions / forces / energy` 加 host 只读 `globals`（§3.8）；模块配置经 `setModuleManifest(JSON)` 原样交给 `molink_module_create`；
  无每粒子参数；全局参数个数不限，由模块核对。`abi.tool_s` 路径不变。
- 对照：OpenMM 原生 `CustomTorsionForce`，每个二面角一个，同名全局参数，同一公式
  `0.5 κ d²，d = dt − 2π floor((dt+π)/2π)，dt = θ − at`。偏置力在 force group 1，只比 group 1。
- 二面角原子用 openmm-ES manifest 的例子 [1260,1262,1264,1275] / [1262,1264,1275,1277]。**本仓库的 DHFR（openmmtools DHFRExplicit）里这几个原子是不是 residue 79 的 φ/ψ 没有核对**；对拍只要求两边用同一组原子。
- 参数：P0 = κ[200,150]、at[−1.2,2.9]；P1 = κ[300,100]、at[0.5,−0.5]（同 openmm-ES 基准）。

## 结果

**回归**：7 个测试全过，与上一次运行（`experiments/2026-11-02_molink_globals/runs/20261102T162125`）全文 0 行不同。

**[1] 三方对拍**（真值 = Reference CTF；误差 = 与真值之差）：

| 精度 | 时刻 | \|dE\| MOLINK / 原生 CUDA CTF | max\|dF\| MOLINK / 原生 | CV 原子外的力 |
|---|---|---|---|---|
| single | P0 初始 | 1.14e-3 / 1.27e-3 | 1.41e-2 / 1.42e-2 | 0 |
| single | P1（setParameter 后） | 1.61e-4 / 1.61e-4 | 2.25e-2 / 2.28e-2 | 0 |
| single | P1，200 步后 | 2.27e-7 / 3.59e-6 | 9.60e-5 / 1.57e-4 | 0 |
| mixed | P0 初始 | 1.14e-3 / 1.23e-3 | 1.41e-2 / 1.42e-2 | 0 |
| mixed | P1 | 1.44e-4 / 1.50e-4 | 2.25e-2 / 2.28e-2 | 0 |
| mixed | P1，200 步后 | 1.20e-4 / 1.20e-4 | 9.52e-3 / 9.78e-3 | 0 |
| double | P0 初始 | 1.14e-3 / 2.3e-13 | 1.41e-2 / 3.7e-10 | 0 |
| double | P1 | 1.44e-4 / 0 | 2.25e-2 / 3.2e-10 | 0 |
| double | P1，200 步后 | 2.08e-5 / 7.1e-15 | 5.87e-3 / 2.1e-10 | 0 |

（能量单位 kJ/mol，力 kJ/mol/nm；初始 E = 676.7、max|F| = 5841。）

读法：single / mixed 下 MOLINK 与原生 CUDA CTF 误差同量级。double 下 MOLINK 的误差停在 float32 级别，原生是 double 级别：
因为 abi 约定给模块的坐标是 float32（与 Tool S 相同，FP64 用户已决定不做）。openmm-ES 自己报的模块 vs TorchForce double
是力 0.044、能量 2.24e-3，同一量级。不设阈值。

**[2] 中途改参数**（mixed，DeterministicForces，Verlet 1 fs，从静止出发 10 步，第 5 步后 P0 → P1，与 CUDA CTF 比末坐标）：
MOLINK 1.13e-9 nm；对照"晚一步改"2.11e-3 nm；CUDA CTF 重跑一次 0（确定性）。即全局参数经 C ABI 模块也在下一次力评估生效。

**每步时间**（DHFR 23558 原子，mixed，LangevinMiddle 2 fs，2000 步、热身 500，3 个变体交替 5 轮）：

| 变体 | µs/step 中位数（min–max） | 比 base 多 |
|---|---|---|
| base | 816.15（815.52–819.72） | — |
| 原生 CustomTorsionForce × 2 | 817.70（812.77–821.49） | +1.55 |
| openmm-ES 模块经 MOLINKForce | 811.09（809.48–820.59） | −5.06 |

两者都与 base 分不开（base 自身极差 4.2 µs）。作为量级参考：openmm-ES 账本里 TorchForce 路径 A φ/ψ 在 5090 上每步 +246 µs、
平凡 TorchForce +161 µs（`openmm-ES/experiments/2026-10-28_perf_ledger`）。卡不同、脚本不同，没有在同一次运行里对照，只比量级。

## 未做 / 局限

- TorchForce 没有在同一次运行里对照（本程序是 C++，不进 torch）。
- 没跑 nsys（context 数、拷贝数）；没测 CUDA Graphs；只测 2080 Ti。
- 模块的原子编号是否越界只在模块 bind 时查；molink 一侧不知道模块用了哪些原子（不进 IR 读写集）。
- `abi.module` 是实验：缓冲区名、manifest 键（`torsions`、`globals`）、"全局参数个数由模块核对"都没有定稿；不认识的缓冲区是忽略还是报错（模块忽略、Tool S 报错）也没统一。
