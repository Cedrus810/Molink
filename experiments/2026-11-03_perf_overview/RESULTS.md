# MOLINKForce 整体性能概览（2026-11-03，181 kasuga01，2080 Ti）

用户原话：
- 2026-11-03："走起  然后 做完了之后 整体  看看  大概性能"
- 对计划表："跑起来"

脚本 `perf_overview.py`，运行 `run_full.sh`，PID 835191（`pids.txt`），输出 `full_20261103T185717/`（`perf_overview.log`、`perf_overview.json`）。
18:57 启动，18:58 结束。冒烟 `smoke_20261103T182057/` 在第 5 个配置失败（见末节），已修脚本。

## 方法

同 openmm-ES 的 ledger（`openmm-ES/experiments/2026-10-28_perf_ledger/ledger_protein.py`）：
- 一个进程，7 个 Context 同时在卡上，每轮按打乱的顺序各跑一次 `step(2000)`，共 10 轮，热身 500 步；
- 计时 = `step(N)` 前后各一次 `getState(getVelocities)` 之间的墙钟；
- 额外开销 = 与同一轮 base 配对之差的均值，95 % 区间用 bootstrap。

体系：DHFR（openmmtools JAC，23558 原子，PME 0.9 nm，HBonds，LangevinMiddle 2 fs），mixed 精度，CUDA。
所有配置都从同一组坐标出发：在不带 bias 的 System 上 minimize 一次。
φ/ψ（residue 79，原子 [1260,1262,1264,1275] / [1262,1264,1275,1277]）由 openmm-ES 的 `resolve` 解析，TorchForce、MOLINK、原生三方用同一组原子。

用到的版本：
- openmm-ES 模块：0.2.0（`openmm-ES/experiments/2026-11-03_molink_abi_align/`）
- openmm-ES `src`：原地只读 import，时间戳见 `run.txt`
- molink 构建：`build/ldr-20261103T181727`

## 每步时间

| 配置 | ms/step 中位数 | 比 base 多（95 % 区间） |
|---|---|---|
| base（无 bias） | 0.2865 | — |
| 原生 φ/ψ umbrella（CustomCVForce） | 0.3267 | +0.0406 [+0.0398, +0.0417] |
| **TorchForce φ/ψ（openmm-ES 路径 A，CUDA Graphs 开）** | 0.7502 | **+0.4639** [+0.4619, +0.4658] |
| 空 TorchForce（插件底价，Graphs 开） | 0.5637 | +0.2780 [+0.2769, +0.2792] |
| **MOLINKForce φ/ψ（openmm-ES 的 C ABI 模块）** | 0.2991 | **+0.0133** [+0.0126, +0.0139] |
| 原生位置约束（CEF，159 个 CA） | 0.2864 | +0.0007 [+0.0002, +0.0013] |
| MOLINK 位置约束（kokkos.restraint，native_cuda） | 0.2877 | +0.0021 [+0.0014, +0.0028] |

读法：
- 同一张卡、同一次运行、同一组原子：φ/ψ umbrella 的额外开销，TorchForce 0.464 ms，MOLINKForce 0.013 ms，约 35 倍。
- 按整步算 0.750 → 0.299 ms/step，这个体系上吞吐约 2.5 倍（230 → 578 ns/day）。
- TorchForce 的额外开销里，0.278 ms 是不做任何计算的底价（空 TorchForce）。MOLINK 的整个开销比这个底价小一个数量级以上。
- MOLINK φ/ψ 比原生 CustomCVForce（+0.041 ms）还小。CustomCVForce 要另开内层 Context，原因没细查。
- 位置约束：MOLINK +2.1 µs，原生 +0.7 µs，都在 µs 量级。

## 更新的耗时（主机墙钟，50 次的中位数）

每次调用后都跟一次 `getState`，等上传完成。只做 `getState` 本身要 212 µs，下面"净"一列已扣掉。

| 操作 | 含 getState | 净 |
|---|---|---|
| `setParameter`（一个全局参数） | 214 µs | ≈ 2 µs |
| MOLINK 更新 1 万个数的表（`setTableValues` + `updateParametersInContext`） | 1191 µs | ≈ 0.98 ms |
| MOLINK 更新 9 万个数的表（300×300） | 3595 µs | ≈ 3.4 ms |
| openmm-ES 路径 B 更新 100×100 表（10201 个数，`PathBMetaD.set_values`） | 4629 µs | ≈ 4.4 ms |

读法：
- 同等大小的表（约 1 万个数），MOLINK 0.98 ms，路径 B 4.4 ms。
- 路径 B 那次调用里还有 OpenMM 在宿主上重算样条；MOLINK 只搬数，插值归模块。两者做的事不完全一样，只比量级。
- MOLINK 的这次更新还**连带重传了全部每粒子参数**：23558 × 5 个 double ≈ 0.94 MB，比 1 万个数的表（0.08 MB）大得多，耗时大概主要在这里，没单独量。只改表时不重传参数，是一个明显可做的优化。
- 按段长 500 步算：一次 1 ms 的更新相对 500 × 0.29 ms ≈ 145 ms 的计算，约 0.7 %。

## 局限

- 只在 2080 Ti、只用 DHFR、只有 mixed 精度、只跑一次（10 轮）。没有大卡的数。
- TorchForce 只测了 Graphs 开；路径 B 的每步时间没测（MOLINK 侧还没有路径 B 的模块）。
- 没跑 nsys，开销的构成没拆。
- 这里的 base（0.29 ms/step）与 11-02 C++ bench 里的 DHFR（0.81 ms/step）不是同一套参数（这里是 openmmtools JAC，PME 0.9 nm），两组数不要混比。

## 冒烟时发现的问题（原因未查）

在带 `MOLINKForce("abi.module")` 的 CUDA Context 上调 `LocalEnergyMinimizer.minimize`，报 "Specified a Platform for a Context which does not support all required kernels"。
- 同一脚本里，不带 MOLINKForce 的 Context 和带 TorchForce 的 Context，minimize 都正常。
- 推测（未验证）：minimize 内部另建了一个 Context，而 `abi.module` 只有 CUDA 实现。
- 绕法：先在不带 MOLINKForce 的 System 上 minimize，再把坐标交给带 MOLINKForce 的 Context（本脚本就是这样做的）。
- 已告诉 openmm-ES（他们的 `api.Job` 在 fresh start 时会 minimize）。

## 补：5090（fulda）上同一脚本（2026-11-04）

见 `experiments/2026-11-04_fulda_5090/RESULTS.md`。φ/ψ umbrella 额外开销：TorchForce +0.246 ms/step，MOLINKForce +0.0034 ms/step（约 72 倍）；整步 0.388 → 0.145 ms。空 TorchForce +0.161 ms 与 openmm-ES 10-28 的 5090 账本一致。
