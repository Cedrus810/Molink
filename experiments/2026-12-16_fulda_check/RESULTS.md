# 12-16 新功能在 fulda 5090（sm_120）上的冒烟（2026-12-16）

用户 2026-12-16："跑"（当时 openmm-ES、h-dex 两个窗口都说 fulda 已空）。启动前查过：load 0.02，GPU 0 %。
脚本 `run_fulda.sh`，输出 `fulda_20261216T092149/`，09:21:49–09:23:32 共约 1.7 分钟，环境用 180 副本的 openmm_dev（只读）。

| 项 | 内容 | 结果 |
|---|---|---|
| 入口 `kernelcraft_region` | 对 oracle：初态、改全局参数、换表、500 步后；`molink run` 跑 1000 步再续跑到 2000 步 | 四处 PASS；续跑正常 |
| 本地 MetaD | GPU 表对宿主网格（第 1、5、20 次沉积后）；连续 3000 步 vs 1500 步 + 续跑 | 三处 PASS；energies、HILLS、V 逐字节相同 |
| com_distance | 对 CustomCentroidBondForce，PTP1B | 初态、改 at、300 步后全 PASS |
| gyration | 经入口，对 CustomCVForce（常数质量参照），PTP1B | 初态、改 at、300 步后全 PASS |

入口、MetaD 的能量 / 力数字与 kasuga01 逐位相同（同一套 kernel 源码，sm_120 构建）。ms/步含启动开销，只是冒烟，不当计时。
