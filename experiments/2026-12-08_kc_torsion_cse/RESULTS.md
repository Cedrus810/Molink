# KERNELCRAFT 二面角共享计算（torsion CSE lowering，ABI 13）（2026-12-08）

用户 2026-12-08："然后 我们没啥事儿补一补代码"。做的是 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §2 第 1 条：共享几何在计划里只求值一次，保留各自的参数、求导和力累加；验收要检查实际计划里的求值次数，对拍逐项能量、总力和改参后的结果。全程没跑 git，改动未提交。

## 结论

- **做出来了，结果对，但默认关闭。** 新模板 `kc_tpl_torsion_shared`（ABI 13）：一个唯一二面角一个 warp，几何和 ∂φ/∂x 只算一次；φ、cos、sin 各成员并行算自己的 cv 和能量；dU/dφ 按固定次序归约后一次施力。
  - PTP1B C2 计划：请求 20 次，实际 8 次（`explain.cse.lowered`）；
  - 能量与 batch 逐位相同；
  - 在 OpenMM 里与 batch 的能量、力差都是 0；
  - 对 OpenMM 原生 double 参照，两个构型都 PASS。
- **为什么默认关闭**：2080 Ti 上，小规模时共享模板反而慢。

  | 规模 | batch | 共享 | 共享 / batch |
  |---|---|---|---|
  | C2：20 个成员 / 8 个唯一 | 6.91 µs | 8.64 µs | 慢 25% |
  | 192 / 64 | 13.44 µs | 12.55 µs | 快 7% |
  | 1536 / 512 | 84.2 µs | 34.7 µs | 快 2.4 倍 |
  | 12288 / 4096 | 433 µs | 176 µs | 快 2.5 倍 |

  - 表中是 nsys 量的 kernel 中位数（`nsys_kernel_bench_v5`、`nsys_scale_*`）。后三行的体系只有 64 个原子，原子写冲突偏重，会放大 batch 的劣势。
  - 小规模下耗时由单条 FP64 依赖链的延迟决定，共享省下的是计算量，却多了一次同步和一次归约。
  - 宿主层（PTP1B，OpenMM 里）共享比 batch 每步多 20.7 µs（区间 4.2–37.9），比 kernel 差（约 1.7 µs）大得多，原因**没查清**；三次冒烟时 GPU 上都有别的进程。
  - 所以 `torsion_cse` 默认是 False：计划与 ABI 12 相同，只有 `abi_version` 变成 13。打开时，只在融合的 torsion 组里确实有重复二面角时才换用共享模板。
- **下一步（要用户定）**：把共享模板接进 cost model（microbench、标定、选择），按规模自动选；否则只能手动打开。拐点在 20 到 192 个成员之间，我没有依据定一个固定阈值。

## 改动

`compiler/kernelcraft/` 下，改前备份为各文件旁的 `.bak_20261208`：
- `backends/cuda/kernels/templates.cuh`：`k_torsion_shared`、`TSH_GI`。
- `backends/cuda/kernels/templates.cu`：C ABI `kc_tpl_torsion_shared`；实例化清单加 `shared:cv_torsion_bias`；`kc_kernel_info` id 10。
- `backends/cuda/kernels/executor.cu`、`kc_api.h`：op 码 18、写槽位。
- `backends/cuda/kernels/kc_runtime.cu`、`binding_table.py`：ABI 12 → **13**（只新增）、签名、`KERNELS_PER_FUSED`、`FUSED_OUT_POS`。
- `lowering/templates.py`：`torsion_groups`、`pack_torsion_shared`（成员表保持原序，所以全局参数绑定位置不变；超过 32 个成员的组拆开）、`INSTANTIATIONS` / `_LIB_NAMES`。
- `lowering/memory.py`：槽角色。
- `runtime/executor.py`：`lower(..., torsion_cse=False)`。
- `runtime/force_region.py`：`export(..., torsion_cse=False)`，打开时 `explain.cse.lowered` 记 `{kind, requested, unique}`。
- `tests/md/test_torsion.py`：新增 7 个测试，覆盖计划结构与分组表、无重复时计划不变、绑定位置、对 batch / oracle、正反原子序混合、改参后对 oracle、kernel 无 spill。

构建（kasuga01，只编不改环境）：
- `build/kernelcraft-abi13/sm_{75,86,120}`：`/opt/cuda` nvcc，配置同 abi12；
- `build/kc_module-abi13`：openmm_dev nvcc + conda 编译器，同 abi12。

ABI 10、11、12 的目录都没动。

## 测试与验收

- KERNELCRAFT 整套（`KERNELCRAFT_LIB_DIR=build/kernelcraft-abi13`，openmm_8.6_dev，kasuga01 2080 Ti）：**359 passed、2 skipped**（`tests_abi13.txt`；11-23 是 352）。第一次跑时 `test_python_table_matches_library` 失败，原因是 Python 模板表漏了 `shared:cv_torsion_bias`，补上后通过。
- PTP1B C2（`ptp1b_c2_cse.py`，由 11-23 的 `ptp1b_c2.py` 改出；`run_ptp1b_k01.sh`）：
  - openmm-ES 的 `layer_C2.yaml` 已不在，CV 改读 11-23 存下的 `cvs.json`，因此去掉了 ost_geom_bias 臂和 decide；
  - 最终版 kernel：`ptp1b_20261208T233926/`，CORRECTNESS ALL PASS；kcf（共享）与 kcb（batch）的能量、力差都是 0；
  - 冒烟计时（8 轮 × 1000 步）：kcf +70.8、kcb +50.1、kcu +192.0、omm +1782 µs/步，base 577 µs/步。

## 过程中的四版 kernel（2080 Ti，nsys 中位数，C2 规模）

1. 一个二面角一个线程，成员串行：宿主层比 batch 慢约 20 µs/步。
2. 一个 warp，但 `atan2` 放在线程 0：13.3 µs，batch 10.7 µs。
3. 成员参数放到同步之前读：12.7 µs，batch 10.4 µs。
4. （最终版）∂φ/∂x 由空闲 lane 与成员并行算：8.64 µs，batch 6.91 µs。这一轮 GPU 时钟或负载和前几轮不同，绝对值整体偏低。
