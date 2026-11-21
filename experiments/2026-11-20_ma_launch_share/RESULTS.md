# M-A 第 0 步：MOLINK 模块每步的发射开销占比（2026-11-20；只读现有 nsys 数据，没上 GPU）

来由：`docs/INDEX.md` §6.2 M-A（openmm-ES TODOLIST 1120-14："先测 launch 占比"；"无收益时保留 profiling 结论"）。
用户 2026-11-20："这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"；对 openmm-ES 窗口说的"对面 更急的就是这个啊"
（经该窗口转述，本窗口没有直接收到）。

## 数据与方法

- 数据：openmm-ES `experiments/2026-11-10_molink_perf/run_fulda_v2/nsys/{h25,h64,h256,rmsd159s}.sqlite`，只读。
  条件：RTX 5090（fulda），DHFR 23,558 原子，mixed，LangevinMiddle，预热 200 步 + 1000 步，`nsys profile -t cuda`；
  `ost_geom_bias` 0.6.1（现在是 0.8.7）。h25/h64/h256 = hydration L = 25/64/256；rmsd159s = 159 个 CA 的 RMSD。
- 脚本 `analyze_nsys.py`。取最后 1000 步，以 `integrateLangevinMiddlePart1` 的开始时刻分步。MOLINK kernel 指
  gather/scatter（molink runtime）与 hyd/hydSolute/pairForce/geomBias/pairReduce/msd；发射 API 与 kernel 用 correlationId 关联。
- 输出 `analysis_5090_v2.tsv`。

## 结果（每步平均，µs）

| 用例 | 每步墙钟 | GPU 忙 | GPU 空闲 | MOLINK kernel GPU 时间 | MOLINK 发射 CPU 时间（kernel 个数） | OpenMM 发射 CPU 时间（kernel 个数） | CPU 等 GPU（cuEventSynchronize） | MOLINK 段内 GPU 空闲 |
|---|---|---|---|---|---|---|---|---|
| h25 | 168.7 | 157.6 | 11.0 | 41.0 | 14.7（7） | 55.8（32.2） | 63.9 | 1.9 |
| h64 | 184.2 | 172.0 | 12.2 | 56.9 | 14.6（7） | 55.4（32.2） | 79.7 | 2.1 |
| h256 | 282.5 | 269.8 | 12.7 | 153.2 | 14.4（7） | 55.3（32.2） | 177.4 | 2.4 |
| rmsd159s | 153.9 | 142.3 | 11.6 | 23.5 | 12.6（6） | 55.6（32.2） | 51.7 | 0.7 |

读法：
- GPU 每步忙 93–95%；CPU 每步还要在 cuEventSynchronize 里等 GPU 52–177 µs。说明 CPU 跑在 GPU 前面，发射不在关键路径上。
- MOLINK 自己那段（第一个到最后一个 MOLINK kernel）里 GPU 只空 0.7–2.4 µs/步。只捕获 MOLINK 的 kernel，能省的上限就是这个量，
  约占每步墙钟的 0.5–1.4%。
- 整步 GPU 空闲 11–13 µs（约 7%）。这里面大部分在 OpenMM 自己的 kernel 之间，M-A 只捕获 MOLINK 的部分，碰不到。
- 全程平均下来，MOLINK 每次 `cudaLaunchKernel` 的 CPU 时间是 9.3 µs，比 OpenMM 的 `cuLaunchKernel`（1.8 µs）高，
  但稳态每次约 2 µs（14.7 / 7）。高出来的部分来自预热和最小化阶段，没细查。

## 结论

这四个用例（中等体系、5090、单 walker）里，MOLINK 的发射开销不在关键路径上。M-A（MOLINK 层 CUDA Graph）每步最多省约 2 µs，
不到 1.5%。按 1120-14 的完成标准，这属于"无收益时保留 profiling 结论"。

## 没覆盖的（结论不外推到这些情况）

- **小体系**（每步 GPU 时间短到和 CPU 发射时间相当时，会变成发射受限）。openmm-ES 的 ala2 一类体系在 MOLINK 路径上没有 nsys 数据。
- 现行模块 0.8.7、多 CV 同时开（CVGraph 场景）、多 walker、4090。数据是 11-10 的 0.6.1，单一 CV 类型。
- 每个模块单独一个 Force 时，kernel 数会按模块数增加（这是 M-B 的问题，不是 M-A 的问题）。

## 下一步（建议，待用户定）

- M-A 暂不施工，保留本结论；只有当小体系或多模块场景实测出发射受限时再重开。
- 要排除小体系这个缺口，可以在 181 上对 openmm-ES 的一个小体系 MOLINK 用例跑一次 nsys（冒烟级，几分钟）。
