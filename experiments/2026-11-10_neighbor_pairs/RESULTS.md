# 邻居表（借 OpenMM 的 nonbonded 邻居表）冒烟（2026-11-10，181 kasuga01，2080 Ti）

用户原话（2026-11-10）："对的 设计然后解除挂起"；"可以开工"。设计稿 `docs/NEIGHBOR_LIST_DESIGN.md` §3 步 1–3。

- 脚本 `run_np.sh`，PID 3174567（`pids.txt`），输出 `runs/20261110T144412/`，exit=0。启动前 181 load 1.92，GPU 0 %。
- 构建 `projects/openmm-kokkos/build/np-20261110T144412`（插件 sm_75，probe 用新的 `CUDA_ARCHITECTURES "75;86;89;120"`）。编译 14:44 → 15:03（大部分是 NFS），测试 15:03 → 15:05。
- 构建日志：没有来自新文件的 warning；`"module" is parsed as an identifier` 两条是原来就有的（行号随改动移了）；SWIG Warning 453 共 122 条，与以前相同。

## 结果（`summary.txt`）

| 测试 | 本次 | 上次（`2026-11-03_abi_module_loader/runs/20261104T163859`） |
|---|---|---|
| `test_neighbor_pairs_cuda`（新） | 84/84 | — |
| `test_abi_module_cuda` | 121/121 | 121/121 |
| `test_molink_serialization_cuda` | 9/9 | 9/9 |
| Python 冒烟（SWIG） | 11/11 | 11/11 |

## `test_neighbor_pairs_cuda` 测了什么

同一个 Context 里两份 `abi_probe` 对势：group 1 用 runtime 给的 `neighbor_pairs`，group 2 由模块自己枚举全部对（不用邻居表）。两边都按 r < d_max（0.6 nm）取对、64 位定点求和，所以只要看到的对集合相同，结果就逐位相同。判据是"相等"，不是容差。

- 体系：3000 个粒子随机放进盒子（三斜 3.2 / 3.4 / 3.6 nm，另测直角盒），NonbondedForce CutoffPeriodic 1.0 nm、零电荷零 LJ（只为让 OpenMM 建表），每 3 个粒子加一对排除。A 组每 7 个取 1（429），B 组每 3 个取 1（1000），在 21 的倍数上有交集。
- count 模式（能量 = d_max 内的对数，整数）：A×B 约 9900 对，A 组内部约 2100 对，list 与 brute 全部相等 → 对集合没有缺、没有重复。
- taper 模式（U = 3.5·Σ(1 − r²/d²)²）：能量相等、全部原子的力逐位相同。
- 每种组合都过的情形：初始；Langevin 600 步后（途中 OpenMM 重排原子）；`setPositions` 大位移后直接只算 group 1；先只算 nonbonded 的 group 0、再算 group 1（核对时发现的风险点，设计稿 §1.2 末段）；盒子放大 5 %；`loadCheckpoint` 后；再跑 300 步。
- 组合：三精度 × count / taper（三斜、A×B）；mixed 直角盒；mixed A 组内部 × count / taper；**初始容量设成 16**（远小于实际约 9900 / 2100 对）的 A×B count 与 A 组内部 taper 也全部相等，说明溢出后扩容、整次重算的路径（§2.5）工作。
- CPU 平台（宿主中转，host 上按 d_max 暴力建对表）：taper 逐位相同。
- 报错：System 没有用 cutoff 的 NonbondedForce；d_max 1.5 > cutoff 1.0；非 `abi.module` 后端调 `addNeighborList`；组内原子重复。
- XML：带两张邻居表的 MOLINKForce 存 → 读 → 再存逐字相同（127128 字节），字段全对。

## 没做 / 局限

- 只在 2080 Ti、OpenMM 8.5.2.dev（36a30cb）上测了；转换读的是 OpenMM 内部数组，换版本要重测。
- 没有计时：每步转换要扫一遍全体系的块表，耗时多少、块标记筛掉多少，在设计稿第 4 步（openmm-ES hydration 接入后在 5090 上）测。
- 对表顺序不确定（OpenMM 主表本身就用原子加分配位置）；probe 用定点求和所以结果确定。openmm-ES 的模块怎么处理由他们定（设计稿 §2.6）。
- 没有测 barostat（改盒子用的是 `setPeriodicBoxVectors` + 按比例缩放坐标）。
