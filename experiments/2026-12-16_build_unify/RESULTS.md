# v4 在 fulda 上重新准入；jax_mlp 统一构建与溢出检查作用域；KERNELCRAFT 模块 create 核对 op（2026-12-16）

用户 2026-12-16："修代码去   v4 跑 。。。。"

## 1. fulda 5090 按 v4 重新准入

- 脚本 `experiments/2026-12-07_h2_force_admission/fulda/readmit_v4.sh`。脚本先等 GPU 空：当时另一个窗口在 fulda 上跑 LPSPLUS 的 c3_bench 计时，
  11:41 结束后才开始。旧登记备份在 `fulda/registry_v3_20261216/`。
  - pair_mlp：admitted，FD residual 7.1e-5，运行前核对通过；
  - DPA4：admitted，FD residual 2.85e-4，运行前核对通过（`readmit_v4_*.log`，exit=0）。
- 两台机器的四份登记现在都是 `force_provider_gpu_v4`。

## 2. jax_mlp：统一构建，溢出检查按 Context 作用域

- `sdk/modules/jax_mlp/jax_mlp_module.cpp`（备份 `.bak_20261216`）：
  - 读 config 里可选的 `"tag"`；
  - 新导出 `molink_jax_mlp_check_overflow_tag(tag, msg, n)`，旧的检查函数等于不限 tag。
  - 溢出标志和 enqueue 原本就是每实例的，只有提交前检查遍历全进程。
- `molink/jaxmlp/force.py`（备份 `.bak_20261216`）：JaxForce 生成 `jax-<12 位>` 的 tag 写进 config，`register_overflow_check(module, tag)` 带作用域登记。
- **统一构建** `build/jax_mlp-20261216/libmolink_jax_mlp.so`：用 openmm_dev 的 conda 编译器编（构建脚本不带主机特有的指令集选项）。
  kasuga01 和 fulda 都用这一份。
- **实例换库**（实例文件先备份为 `.bak_20261216`）：
  - `experiments/2026-12-07_h2_force_admission/instance.json`：kasuga01 原用 12-03 的 `b2_5/build`；
  - `fulda/instance_pair.json`：fulda 原用 12-04 的 `mace_fulda/build`。
  - 两份原来的库都没有溢出检查，现在都指向统一构建，并按 v4 重新准入：
    - kasuga01：admitted，FD residual 7.1e-5，不再提示缺溢出检查；
    - fulda：admitted，FD residual 7.1e-5（`readmit_v4_newlib_pair.log`）。
- **作用域验证**（`check_jax_scope.py`，kasuga01，`k01_20261216T114706/`）：同一进程两个 Context 都用统一构建。
  - A = 容量过小的 pair_cap20000：A 的力评估报溢出，A 作用域的检查报错；
  - B = 正常的 pair_cubic：照常运行，B 作用域的检查通过。
  - **PASS**。

## 3. KERNELCRAFT 模块 create 时核对计划 op

- `kernels/executor.cu`、`kc_api.h`（备份 `.bak_20261216`）：新增 `kc_op_supported(op)`。
- `molink_module/kc_molink_module.cu`：读完计划后逐条核对。不认得的 op 在 create 时报错，说明里写 op 号、本模块的 ABI，并提示重编。
  以前要到第一次力评估才报"未知 op 码"。
- 验证（`check_kc_op.py`）：正常计划照常；把一个发射改成 op 99，建 Context 时报
  `plan_file launch 1 uses KERNELCRAFT op 99, which this module build does not know (module KERNELCRAFT ABI 15); rebuild …`。**PASS**。
- 已经编好的旧模块（ABI 13 等）没有这项核对，仍在第一次评估时报错。这种情况由 `molink run` 的首次求值诊断接住
  （`experiments/2026-12-16_admission_loaded`）。

## 回归

- MOLINK **295 passed**，KERNELCRAFT **453 passed**、2 skipped（本目录 `tests_*.txt`）。
- kasuga01 本地 MetaD 端到端 `experiments/2026-12-16_kc_local_metad/k01_20261216T115243/`：PASS，续跑逐字节相同。
