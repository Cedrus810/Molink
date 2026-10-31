# M1：在 molink 内构建 openmm-kokkos 快照并复跑 CUDA 对拍（2026-10-29，181 kasuga01）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3 M1。脚本 `run_m1.sh`；日志 `configure.log`、`build.log`、`test_kokkos_force_cuda.txt`。

## 设置

- 源码：`projects/openmm-kokkos/`（2026-10-29 快照，未改一行）。
- 构建目录：`projects/openmm-kokkos/build-k01/cuda-plugin`。
- Kokkos：原项目的 `/home/ruigengji/openmm_kokkos/third_party/kokkos-install-cuda-sm75`（快照没拷 third_party）。
- 编译器与参数同原项目 `build-k01/cuda-plugin/CMakeCache.txt`：conda `x86_64-conda-linux-gnu-c++`，Release，`OPENMM_DIR=openmm_dev`。
- GPU：RTX 2080 Ti，跑前 0% 利用率、无计算进程。

## 结果

- `test_kokkos_force_cuda`：**83 PASS / 0 FAIL，退出码 0**。
- 与原项目 2026-10-28 的结果（`/home/ruigengji/openmm_kokkos/results/P1-4/test_kokkos_force_cuda_kasuga01.txt`）比：测试条目与每条的 PASS/FAIL 判定逐条相同（按条目名逐行 diff 一致）。具体误差数值未逐个比较。
- 确认用的是快照的构建：测试二进制的插件目录编译期写死为 `projects/openmm-kokkos/build-k01/cuda-plugin/plugins`，`ldd` 显示 `libOpenMMKokkos.so` 来自快照构建目录。
- 编译警告：nvcc_wrapper 多个 `-O` 旗标、`interop_experiments.cpp` 的部分重载警告、Kokkos 的 CXX extensions 提示；无错误。

## 结论

快照可以在 molink 内独立构建，CUDA 对拍结果与原项目一致。冒烟一次，未做性能测量。
