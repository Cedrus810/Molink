# Kokkos 5.2.2 CUDA 安装：sm_120 与 sm_89（2026-11-04，181 kasuga01 编译）

用户原话（2026-11-04）：
- "可以  编译一个（当然 我们lab 还有 3090  4090  4080ti 5080  等设备 把各种设备都给 编了 可行吗？"
- "是的顺手编。。。"

| 安装 | Kokkos_ARCH | 用途（卡） | 脚本 | PID |
|---|---|---|---|---|
| `projects/openmm-kokkos/third_party/kokkos-install-cuda-sm120` | BLACKWELL120 | RTX 5090 / 5080 | `build_kokkos.sh` | 273115 |
| `projects/openmm-kokkos/third_party/kokkos-install-cuda-sm89` | ADA89 | RTX 4090 / Ada 40 系 | `build_kokkos_sm89.sh` | 274545 |

已有：sm75（2080 Ti）、sm86（3090）。

## 选项

照抄已有的 sm75 安装（它的 `KokkosConfigCommon.cmake`），只换 arch：
- devices `SERIAL;CUDA`，C++20，Release，静态库；
- 其余用默认值（`DEPRECATED_CODE_5` 等在 5.2.2 里默认开，已查 `kokkos_enable_options.cmake`）；
- 编译器：`openmm_dev` 的 nvcc 12.9 + conda g++ 14.3，经 `nvcc_wrapper`，只调用、不改环境。

装好后核对 `KokkosConfigCommon.cmake`：两份的 devices、options、C++ 标准与 sm75 一致，arch 分别为 `BLACKWELL120`、`ADA89`。

源码解压在 `third_party/kokkos-5.2.2`，构建目录 `third_party/kokkos-build-cuda-sm{120,89}`，都留着，重跑脚本只补没做的部分。

## 耗时（两份同时，各 16 个编译进程）

| 阶段 | 时间 | 说明 |
|---|---|---|
| 解压源码 | 18:36 → 19:02（26 min） | 12 MB / 1553 个小文件写 NFS；sm_89 等它解压完 |
| configure | → 19:10（8 min） | |
| 编译 | → 19:13（**3 min**） | |
| install | → 19:33（20 min） | 约 850 个头文件写 NFS |

几乎全部时间花在往 NFS 写小文件，编译本身只要 3 分钟。

## 还没做

用这两份安装编 MOLINK 插件（每种架构一份），以及在 5090 上测原生 sm_120 版本。见 `docs/HANDOFF_2026-11-04.md` §4。
