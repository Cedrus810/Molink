# openmm-ES 复杂负载的 nsys：各 CV 族的 GPU 开销（2026-11-20，fulda RTX 5090）

目的：给 M-D 第二段（照 openmm-ES 的 CV 语义补 KERNELCRAFT 算子 + CSE）排先后。
用户 2026-11-20："不知道 （对面也没全试验过"、"先让对面搞定 复杂负载的 代码写作"，对计划表答"跑"。

## 做法

- 负载：openmm-ES `experiments/2026-11-20_cvgraph/complex_workload.py`（openmm-ES 窗口写好并在 fulda 冒烟通过），
  `--no-metad --steps 3000 --checkpoint-every 20`。DHFR mixed，31 个 CV：hydration（7023 水氧 × 256 溶质重原子，约 180 万对）、
  q6（全部 7023 水氧）、PATHMSD（80 CA × 20 帧）、24 个 coordination、三层嵌套 combine。一个 MOLINKForce，模块 0.8.8（build_v12），
  插件 `np-20261110T155946`。**`neighbor: false`：hydration 和 q6 都没用邻居表**（这条命令的默认）。
- `run_profile.sh`：`nsys profile -t cuda --export sqlite`，19:45–19:46，exit 0。Python 用 180 挂过来的 openmm_dev。
- `analyze_profile.py`：以 `integrateLangevinMiddlePart1` 分步，跳过前 500 步，统计其余 2499 步。输出 `kernels.txt`（逐 kernel）、`families.txt`（按族）。

## 结果（`runs/20261120T194503/`）

每步墙钟中位数 1201 µs（p10 1194，p90 1265），GPU 忙 1194 µs，GPU 是关键路径。

| 族 | 每步 GPU 时间 | 每步 kernel 数 | 主要 kernel |
|---|---|---|---|
| **q6 / Steinhardt（全部水氧）** | **820 µs** | 4 | stForceKernel 476、stCentreKernel 334 |
| 边界上的 torch float64 读数（摊到每步） | 361 µs | 0.46 | CatArrayBatchedCopy、fused_div_pow_…、Kernel2…（只在段边界发生，单次很重） |
| OpenMM 自身（PME、nonbonded、约束、积分） | 约 161 µs | 33 | computeNonbonded 28、findBlocksWithInteractions 14… |
| **hydration** | **144 µs** | 2 | hydKernel 141 |
| **PATHMSD** | **56 µs** | 2 | msdKernel 43、pathKernel 13 |
| geomBias（各 CV 的偏置 + 嵌套 combine） | 40 µs | 1 | geomBiasKernel |
| **coordination（24 个）** | **21 µs** | 4 | pairForceKernel 10、pairSharedKernel 7 |
| MOLINK gather / scatter | 5 µs | 2 | |

读法：
- 在这个负载（不用邻居表）里，**q6 一项就占了每步中位数的约 69%**，hydration 约 12%，PATHMSD 约 5%，coordination 只有约 2%。
- torch 读数不是力的计算：它是段边界上用 float64 重算 CV 值的宿主读数（openmm-ES 的 E4 约定），单次很重，摊到每步 361 µs。
  openmm-ES 冒烟时 A 组各段在 1.94–4.08 ms/步之间抖，很可能就是这个原因【推断，没逐段对照】。这一项不归 KERNELCRAFT，但值得告诉 openmm-ES。
- **重要前提**：q6 和 hydration 都是没用邻居表的全部配对版本。用邻居表（`--neighbor`）后排序可能完全不同，还没测。

## 对照：加 `--neighbor`（openmm-ES 窗口 19:50–19:51 在 fulda 跑，用户对它说"可以"；结果在 openmm-ES `experiments/2026-11-20_cvgraph/profile_neighbor/`）

同一命令只多 `--neighbor`，用本目录的 `analyze_profile.py --skip 500` 只读分析。按族归类的规则是 openmm-ES 自己写的，本窗口没复核【未核实】。

| 族 | 不用邻居表（本目录） | 用邻居表（openmm-ES） |
|---|---|---|
| 每步墙钟中位数 | 1201 µs | 1082 µs |
| q6 / Steinhardt | 820 | 745（stForce 446、stCentre 258、stMask 32） |
| torch 边界读数 | 361 | 361（不走邻居表） |
| hydration | 144 | 55（hyd 35、hydMask 17）；另有两者共用的 OpenMM 邻居对 29 |
| PATHMSD | 56 | 55 |
| geomBias / combine | 40 | 40 |
| coordination（24 个） | 21 | 17 |

openmm-ES 的判断：q6 用邻居表几乎没降，推断成本在每个中心的计算本身，不在找对，很可能是它们模块的实现问题，它们去查；照搬到 KERNELCRAFT 时不要把它当成 q6 的固有成本。torch 读数也归 openmm-ES。

对 M-D 第二段的含义（Claude 推断，未测）：
- 这个负载里贵的都是单个大 kernel（q6、hydration、PATHMSD）。KERNELCRAFT 的融合主要省"很多小 CV"的发射和中间读写（第一段实测：32 个小 CV 融合后 +18.5 µs，不融合 +254 µs），对单个大 kernel 帮助有限，它们的开销取决于 kernel 本身的算法和实现。
- 很多个小 CV 的部分（24 个 coordination 合计 17 µs；geomBias / combine 40 µs）在 openmm-ES 模块里本来就已经批量算了，留给融合的空间不大。
- 所以照搬 openmm-ES 的 CV 到 KERNELCRAFT，在这个负载上预期收益有限。收益更可能来自 q6 的实现（openmm-ES 在查）和 torch 读数。
