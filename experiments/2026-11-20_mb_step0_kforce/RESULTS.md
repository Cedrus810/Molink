# M-B 第 0 步：每多挂一个 abi.module Force，每步多花多少（2026-11-20，fulda RTX 5090）

来由：`docs/MULTI_MODULE_FORCE_DESIGN.md` §5 第 0 步（ARCH §13：先有瓶颈依据，再加抽象层）。
用户 2026-11-20："直接去 fulda测去 181 有东西 你和openmm-ES 俩人今天下午公用 fulda"。

## 做法

- 脚本 `kforce_perf.py`：由 `../2026-11-10_neighbor_perf/neighbor_perf.py` 改来，体系、配对计时、bootstrap 方法都相同。
  启动脚本是 `run_fulda.sh`，会等 GPU 空闲再跑。构建用 `np-20261110T155946`（11-19 在 fulda 上用过，这次没有重编）。
- 体系：DHFR 23,558 原子，PME 0.9 nm，HBonds，LangevinMiddle 2 fs，CUDA mixed。
- 配置：
  - `base`：不挂 MOLINKForce。
  - `probe_K`：K 个分开的 `abi_probe` Force，没有对势，k = 0。
  - `conv_K`：在 `probe_K` 基础上，每个 Force 都声明同一张邻居表（A = 64 个蛋白重原子，B = 7023 个水氧，d = 0.6 nm）；模块不用这张表，所以多出来的只有 runtime 的转换。
  - K = 1、2、4、8。
- 10 轮 × 2000 步，预热 500 步，每轮打乱配置顺序，与 `base` 配对求差，95% bootstrap 区间。
- 运行：`runs/20261120T155017/`，PID 记在 `pids.txt`。导入花了 195 s，卡在 NFS 上（进程 D 状态），之后正常；计时段在 15:54:09–15:54:49。

## 结果（每步比 base 多出的时间，ms；base 中位数 0.1416 ms/步）

| K | probe_K | conv_K | conv_K − probe_K（K 次表转换） |
|---|---|---|---|
| 1 | +0.0063 [0.0061, 0.0064] | +0.0213 [0.0211, 0.0214] | 0.0150 |
| 2 | +0.0234 [0.0232, 0.0235] | +0.0566 [0.0565, 0.0568] | 0.0332 |
| 4 | +0.0601 [0.0599, 0.0602] | +0.1274 [0.1272, 0.1275] | 0.0673 |
| 8 | +0.1372 [0.1371, 0.1373] | +0.2604 [0.2603, 0.2605] | 0.1232 |

读法：
- 每多一个 Force：K 从 1 到 2 多 17.1 µs，2 到 4 每个多 18.4 µs，4 到 8 每个多 19.3 µs。
  只挂第 1 个只多 6.3 µs，可能是被 GPU 原有的空闲时间盖住了（M-A 第 0 步测到每步空闲 11–13 µs）【推断】。
- 每多一张表的转换：每张 15.0 / 16.6 / 16.8 / 15.4 µs，随 K 线性增长，和 `docs/NEIGHBOR_LIST_DESIGN.md` §4 的单表 15 µs 一致。
- 8 个 Force 各带同一张表：每步 0.402 ms，是基线（0.142）的 2.8 倍。

## 对 M-B 的含义

- 每个 Force 的固定开销约 18 µs/步，每张重复的表约 16 µs/步，都随个数线性增长，所以 M-B 有依据。
- 18 µs 里，哪部分会被 M-B 省掉、哪部分不会，**还没拆开**：
  - 会省掉的：gather 和 scatter（11-10 的 nsys 是 3.1 + 1.3 µs GPU）、宿主侧逐原子比对 cellOffsets、每个 Force 的宿主开销。
  - 省不掉的：每个模块自己的 kernel（`abi_probe` 的约束项对 N 个原子各算一遍，k = 0 也照算）。
  - 合起来的 GPU 时间明显不到 18 µs，剩下的可能是 CPU 侧开销，此时 CPU 可能已经成了关键路径【推断，未测】。
- 邻居表去重能省的部分可以直接看：K 个模块用同一张表时，能省 (K − 1) × 约 16 µs/步。

## 没做

- nsys 拆分（GPU kernel 时间对比 CPU 侧开销）：要量化 M-B 合并后到底能省多少，需要这一步。
- 2080 Ti（181 今天让避开）。
- 复杂负载：openmm-ES 已写好 `openmm-ES/experiments/2026-11-20_cvgraph/complex_workload.py`。据 openmm-ES 窗口说（本窗口没复查）：
  脚本用到嵌套 combine，需要模块 0.8.8，要设 `OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v11`；
  用默认的 0.8.7 时，create 会报 "comb_arg must index a CV that is not a COMBINE"。openmm-ES 的 S1 默认把墙和 MetaD 合成一个
  MOLINKForce，设 `run.cv_sharing: false` 可以退回两个 Force，正好用来对照"多挂一个 Force"。
  第一次冒烟失败（PID 1651112），openmm-ES 正在用 0.8.8 重跑。
