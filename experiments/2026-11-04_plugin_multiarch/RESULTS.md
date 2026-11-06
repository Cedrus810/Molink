# MOLINK CUDA 插件：sm_120 与 sm_89 各一份（2026-11-04，181 kasuga01 编译）

用户原话（2026-11-04）："可以  编译一个（当然 我们lab 还有 3090  4090  4080ti 5080  等设备 把各种设备都给 编了 可行吗？"；"是的顺手编。。。"
交接 `docs/HANDOFF_2026-11-04.md` §4 第 1 步。

脚本 `build_plugins.sh <arch>`：cmake 那一行与 `experiments/2026-11-03_abi_module_loader/run_loader.sh` 相同，只换 `KOKKOS_CUDA_DIR`。只编不测（181 是 2080 Ti，跑不了这两种代码）。两份同时编，各 16 进程，PID 297742（sm120）、297745（sm89），见 `pids.txt`。

| 架构 | Kokkos 安装 | 构建目录 | 耗时 | 结果 |
|---|---|---|---|---|
| sm_120（5090 / 5080） | `third_party/kokkos-install-cuda-sm120`（BLACKWELL120） | `projects/openmm-kokkos/build/arch-sm120-20261104` | 19:38 → 19:47（configure 3.5 min，编译 5 min） | exit 0 |
| sm_89（4090 / Ada） | `third_party/kokkos-install-cuda-sm89`（ADA89） | `projects/openmm-kokkos/build/arch-sm89-20261104` | 19:38 → 19:47 | exit 0 |

核对（`console_<arch>.log`、`logs/<arch>/`）：
- `cuobjdump --list-elf / --list-ptx plugins/libOpenMMMOLINKCuda.so`：sm120 构建里 22 个 cubin 全是 `sm_120`、22 个 PTX 全是 `sm_120`；sm89 构建全是 `sm_89`。没有混进别的架构。
- 构建日志 0 行含 "error"；warning 148 行，其中 SWIG 的 Warning 453 有 122 行，与 181 上已通过的构建（`runs/20261104T163859/cuda_build.log`）条数相同。
- 7 个测试程序和 `python/_molinkforce.so` 都已生成。

## 没做

- 没有运行任何测试。sm_120 版本要在 fulda 上跑（交接 §4 第 3 步，需先报计划表）；sm_89 版本要等有 40 系卡的机器。
- 示例模块：见下一节。

## 补：示例模块加 sm_120（2026-11-05；用户："可以 120 就是 5090的啊"）

改了 `sdk/examples/abi_probe/CMakeLists.txt`、`sdk/examples/tool_s/CMakeLists.txt`：`CUDA_ARCHITECTURES 75;86;89` → `"75;86;89;120"`。

**顺带发现的旧 bug**：原来那行没加引号。`set_target_properties` 把 `75;86;89` 拆成 3 个参数，结果是 `CUDA_ARCHITECTURES=75`，外加一个名为 `86`、值为 `89` 的无用属性。所以**以前的两个模块实际只编了 sm_75**。证据：`cuobjdump` 查 `build/tool_s/libmolink_tool_s_cuda.so` 和 `build/ldr-20261104T163859/abi_probe/libmolink_abi_probe_cuda.so`，都只有 `sm_75` 的 cubin 和 PTX。加到 4 个值后参数个数变成奇数，CMake 直接报 "incorrect number of arguments"，这才暴露。加引号后正常。
（3090 / 4090 / 5090 上以前能跑，靠的是 sm_75 PTX 现场编译。）

重编（`build_modules.sh`，181，19:17 → 19:19，`console_modules.log`）：输出到 `build/arch-sm120-20261104/{abi_probe,tool_s}`，**没有覆盖**共用的 `build/tool_s`。两个 `.so` 里都是 sm_75 / sm_86 / sm_89 / sm_120 四份 cubin 加四份 PTX。

openmm-ES 的 `libost_torsion_umbrella.so`（`2026-11-03_molink_abi_align`）本来就带 sm_120 cubin，不受影响（只读 `cuobjdump` 核对）。

只编未测。fulda 上的对照脚本已写好：`experiments/2026-11-05_fulda_sm120_native/run_native.sh`，还没启动。
