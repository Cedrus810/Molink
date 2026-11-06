# kokkos.restraint 移到 OpenMM 自己的 context（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.6。脚本 `run_rst.sh`，PID 4162801（`pids.txt` 第二行），运行目录
`runs/20261102T153619/`，构建 `projects/openmm-kokkos/build/rst-20261102T153619/`，改前构建
`build/ctx-20261102T151911/cuda`（Tool S 已进 OpenMM context、restraint 仍桥接）。15:36 启动，15:51 结束，`exit=0`。无 shim。

## 做法

`kokkos.restraint` 加 `native_cuda` 变体（CUDA 平台默认）：OpenMM context 里、OpenMM 当前 stream 上的普通 CUDA kernel，
运算与 Kokkos functor 逐项相同（直接复用 `kokkos/RestraintOps.h` 的 `minimumImage`）。Kokkos 变体保留，
`MOLINKForce::setVariant("kokkos")` 选用。没有 Kokkos 后端时公共层不初始化 Kokkos（不建 primary context、桥接 stream / event）。

## 结果

**正确性**（`summary.txt`）：与上一次运行全文 0 行不同（只排除计时行与路径行）：

| 测试 | 结果 | 对照 |
|---|---|---|
| `test_kokkos_force_cuda`（native_cuda，默认） | 83/83 | `experiments/2026-11-02_tool_s_openmm_ctx/runs/20261102T151911`：0 行不同 |
| `test_kokkos_force_cuda kokkos`（可移植变体） | 83/83 | 同上：0 行不同 |
| `test_tool_s_cuda` | 121/121 | 同上：0 行不同 |
| `test_m4_plan_cuda` | 37/37 | 同上：0 行不同 |
| `test_kokkos_force`（Reference） | 17/17 | M3 `runs/20261101T055334`：0 行不同 |
| `test_plugin_load`（Reference） | 3/3 | M3：0 行不同 |

即两个变体的能量、力、轨迹都与改前逐位相同。

**每步时间**（DHFR 23558 原子，restraint / CEF 约束 1268 个原子，mixed，2000 步、热身 500，6 个变体交替 5 轮）：

| 变体 | µs/step 中位数（min–max） | 比 base 多 |
|---|---|---|
| base | 813.31（810.24–814.88） | — |
| restraint 改前（改前构建，Kokkos 桥接） | 1070.18（1067.03–1073.60） | **+256.87** |
| restraint Kokkos 变体（新构建，仍桥接） | 1069.11（1067.19–1075.26） | +255.80 |
| restraint native_cuda（新默认） | 808.95（805.82–811.25） | **−4.36** |
| 原生 CustomExternalForce | 813.40（811.63–816.38） | +0.09 |
| Tool S（OpenMM context） | 815.45（812.29–817.25） | +2.14 |

native_cuda 与 base 分不开：差值 −4.36 µs 和 base 自身 5 轮的极差（4.64 µs）同量级。restraint 比 base 快在物理上说不通，这里只读作"额外开销在测量噪声以内"。

`test_m4_plan_cuda` 小体系（300 原子，mixed，7 轮交替）：`kokkos.restraint` 227.56 µs/step（上一次运行）→ **16.25**；
Tool S 23.66 → 23.53。两个数来自不同的运行，只看量级。

**nsys**（DHFR mixed，500 步，`contexts_*.txt`：按 contextId 统计 kernel 数）：
- restraint（native 默认）：kernel 全部在 context 1（19984 个），没有第二个 context 的 kernel。
- Tool S：全部在 context 1（21787 个）。上一次运行 context 2 还有 Kokkos 初始化的 2 个一次性 kernel，这次没有了：没有 Kokkos 后端时不再初始化 Kokkos。
- 本次只统计了 context，没有重做"gather 前 / scatter 后空等"的分析。

## 未做 / 局限

- Kokkos 变体（`setVariant("kokkos")`）仍然桥接，开销与改前相同（+255.80 vs +256.87）。去掉它的桥接仍要 shim 或改 OpenMM（MERGE §7 第 2、4 条，用户未定）。
- 可移植性：native_cuda 只用于 CUDA 平台。HIP 等其他平台目前只有 Kokkos 变体（用户："我们可以给移植版本 写移植版本的东西 （但是我没HIP"）。HIP 没有测过。
- 只在 2080 Ti 上测；单卡、单进程。
