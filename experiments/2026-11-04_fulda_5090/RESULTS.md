# fulda（RTX 5090，sm_120）上的测试与性能概览（2026-11-04）

用户原话（2026-11-04）："好消息 fulda  终于空下来了 快上测试"

脚本 `run_fulda.sh`，在 fulda 上运行，PID 3971904（`pids.txt`；`launch.txt` 里的 3971888 是 ssh 的外层 `bash -c`），输出 `runs/20261104T165730/`。
用 181 上刚通过的构建 `build/ldr-20261104T163859`，没有重编：插件 kernel 按 sm_75 编译，靠内嵌 PTX 在 5090 上 JIT。

## 经过

- 16:57 启动后，卡在 `env.sh` 的 `mamba shell hook`（D 状态）：fulda 上的 NFS（`192.168.1.95:/home/ruigengji`，hard 挂载）不响应，`stat` 一个文件 20 s 超时，别人的 `ls` 也卡在 D 状态。
- 17:44 前后 NFS 恢复，脚本自己接着跑（`run.txt` 时间 17:44，那时 5090 0 %、2 MiB，负载 2.1）；17:56 跑完，`exit=0`。
- 我在 181 上两次看到 run 目录"是空的"，是 181 的 NFS 目录缓存（`acdirmin=21600`）造成的，文件其实已经在了。以后判断要读文件本身，不能只看 `ls`。

## 正确性（与 181 同一份构建）

| 测试 | 结果 |
|---|---|
| `test_abi_module_cuda` | 121/121 |
| `test_molink_serialization_cuda` | 9/9 |
| Python 冒烟（SWIG） | 11/11 |
| `test_molink_globals_cuda` | 83/83 |
| `test_kokkos_force_cuda`（native / kokkos 变体） | 83/83 · 83/83 |
| `test_tool_s_cuda` | 121/121 |
| `test_m4_plan_cuda` | 37/37 |

与 181 的全文差异 0–46 行，都是 GPU 浮点结果在不同卡上的末位差异（如 `test_tool_s_cuda` 的误差数值），判据都在。`exp_abi_module_cuda`（openmm-ES φ/ψ 模块）P0 / P1 各行与 181 相同；中途改参数 1.13e-9 nm vs 晚一步对照 2.11e-3 nm。

## 性能（DHFR JAC，mixed，10 轮交替 × 2000 步；方法同 `experiments/2026-11-03_perf_overview`）

| 配置 | 5090 ms/step | 5090 比 base 多 | 2080 Ti 比 base 多（11-03） |
|---|---|---|---|
| base | 0.1419 | — | —（0.2865） |
| 原生 φ/ψ（CustomCVForce） | 0.1585 | +0.0167 | +0.0406 |
| **TorchForce φ/ψ（路径 A，Graphs 开）** | 0.3880 | **+0.2460** | +0.4639 |
| 空 TorchForce（底价） | 0.3031 | +0.1611 | +0.2780 |
| **MOLINKForce φ/ψ** | 0.1454 | **+0.0034** | +0.0133 |
| 原生 / MOLINK 位置约束 | 0.1417 / 0.1408 | −0.0003 / −0.0012 | +0.0007 / +0.0021 |

- 5090 上 φ/ψ umbrella 的额外开销：TorchForce 0.246 ms，MOLINKForce 0.0034 ms，约 72 倍；整步 0.388 → 0.145 ms（约 2.7 倍）。
- 与 openmm-ES 自己 10-28 在 5090 上的账本对得上：空 TorchForce +0.161 ms（他们 +0.161），路径 A φ/ψ +0.246 ms（他们图精简后 +0.246）。
- 位置约束的差值为负、在 ±1 µs 内，就是噪声。

更新耗时（含一次 `getState` 96 µs，"净"为扣掉后）：

| 操作 | 5090 净 | 2080 Ti 净 |
|---|---|---|
| `setParameter` | ≈ 0.5 µs | ≈ 2 µs |
| MOLINK 表 1 万个数 | ≈ 0.30 ms | ≈ 0.98 ms |
| MOLINK 表 9 万个数 | ≈ 1.32 ms | ≈ 3.4 ms |
| 路径 B 100×100 表（`PathBMetaD.set_values`） | ≈ 1.51 ms | ≈ 4.4 ms |

## 局限

- 一次运行、一个体系、mixed；没跑 nsys。
- 用的是 sm_75 + PTX 的构建在 5090 上 JIT，没为 sm_120 原生编译（Kokkos 没有 sm_120 的安装）；JIT 版本的性能可能不是最优，没比较。
- 这个脚本没有"等 GPU 空闲"，这次碰巧启动时空闲。
