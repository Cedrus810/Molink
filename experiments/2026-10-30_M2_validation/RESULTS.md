# M2 验收结果（2026-11-01，181 kasuga01，Claude）

验证脚本与比较器由 2026-10-30 的窗口准备（见本目录 `README.md`）；本次只改了 `run_m2.sh` 的依赖根目录（`ORIGINAL="$SNAP"`，依赖已拷入 molink，见 `projects/README.md`）。
跑前负载：load 3.8 / 80 线程，GPU 0% 无计算进程。

| 模式 | 运行目录 | 结果 |
|---|---|---|
| host（Reference，Kokkos Serial/OpenMP） | `runs/host.UJ1UWrQE` | `test_kokkos_force` 17 条全过，exit 0；`test_plugin_load` 3 条全过，exit 0 |
| CUDA（2080 Ti，无 shim） | `runs/cuda.SVf6gjaF` | `test_kokkos_force_cuda` 83 条全过，exit 0 |

## 比较

- `compare_logs.py`（条目、分组、顺序、判定）：host 17/17、CUDA 83/83 与基线一致。
- 另做了全文比对（含所有误差数值，只把 `OpenMMKokkos`→`OpenMMMOLINK`、`CalcKokkosForce`→`CalcMOLINKForce` 归一化）：
  - CUDA vs M1（`experiments/2026-10-29_M1_kokkos_snapshot/test_kokkos_force_cuda.txt`）：**0 行不同**。
  - host `test_kokkos_force` vs 原项目历史结果（`projects/openmm-kokkos/results/P1-4/test_kokkos_force_reference_kasuga01.txt`）：**0 行不同**。
- `test_plugin_load` 没有改前基线（原 `build-k01/host` 没有这个测试），只有本次结果。

## 用的是 molink 里的东西（核实）

- 两次运行的 `run.txt` 与 CUDA `CMakeCache.txt`：Kokkos 前缀为 `molink/projects/openmm-kokkos/third_party/kokkos-install-{host,cuda-sm75}`。
- 产物为新库名：`libOpenMMMOLINK.so`、`plugins/libOpenMMMOLINKCuda.so`、`libOpenMMMOLINKRef.so`；测试输出确认装载 `libOpenMMMOLINKCuda.so`、`CalcMOLINKForce` 工厂。
- `ldd`：四个产物无对原目录 `/home/ruigengji/openmm_kokkos` 的依赖。CUDA 插件里有 5 个含原目录路径的字符串，全是 Kokkos 源文件名（`Kokkos_Core.cpp` 等），来自原目录源码树编出的 `libkokkoscore.a`，是报错信息用的文件名，不是运行时要打开的文件。

## 能证明 / 不能证明

- 能：M2 抽公共层 + 改名后，Reference 与 CUDA 的数值与改前逐字相同；molink 构建和运行不再需要原目录。
- 不能：性能（未测）、shim 路径（本次故意不用）、其他卡（sm86 安装已搬入但未在 3090 上跑）、调度器接入、Tool S 后端（M3）。
