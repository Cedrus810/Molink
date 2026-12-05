# cuEquivariance plan 编译耗时：缓存、并行编译、限定候选算法（2026-12-04，kasuga01 2080 Ti）

用户 2026-12-04："好了我们可以继续往下干了是吧"。按交接"下一轮可做的事"第 1 项处理：5090 上首个 cueq Context 要 236 s，其中 plan 回放占 209.7 s。

`libcue_ops.so`（cuequivariance-ops-cu12 0.10.0）的字符串里有四个**未公开**的环境变量：`CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR`、`CUEQUIVARIANCE_OPS_PARALLEL_COMPILE`、`CUEQUIVARIANCE_OPS_PARALLEL_THREADS`、`CUEQUIVARIANCE_OPS_U1D_ALGOS`。用法是从字符串推断的，下面的结论都以实测为准。

## 结论（最终，2026-12-04 16:55）

- **fulda 上用运行库本地副本加 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4` 后，首个 cueq Context 稳定在 10–17 s**（原来 79–556 s），稳态速度（1.886 ms/步）与正确性不变。kasuga01 上 18 s 降到约 4 s。
- `U1D_ALGOS=4` 写进运行脚本，不写进代码，并在文档醒目提示（用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。这是未公开的变量，升级 cue、换模型或换架构后要重新验证。
- fulda 的运行库副本在 `/home/cyanus/molink_rt/`（用户同意复制），环境设置照 `fulda_local.sh`。
- NVRTC 缓存不能用（用缓存执行时出错或卡死）；并行编译在 OpenMM 进程里没有收益。
- 逐节过程如下；第 4 节末尾的"阶段结论"是当时的判断，已由第 5 节补充。

## 1. NVRTC 缓存：不能用

- C 回放程序（只编译 plan，不执行）：写缓存 100 s（342 个文件，6.5 MB）；命中后 2.0 s，再次命中 0.5 s；handle 全部一致。（`out_k01/`）
- OpenMM 端到端（`run_omm_cold/`、`run_omm_warm/`、`run_cueq_cached/`）：
  - 在 OpenMM 进程里写缓存：回放 129.6 s，执行正常（6.69 ms/步）。
  - 命中缓存：回放 1.1 s，但第一次求值卡住（CPU 100%、GPU 0%，7 分半没有进展，已按 PID 停掉）。
  - 用 C 程序生成的缓存：回放 0.46 s，第一次求值报 `execute_uniform_1d_cuda threw: kernel.cuh line=721: CUDA driver error encountered`。
- 结论：只能加速编译阶段，用缓存执行时要么出错、要么卡死。不采用。

## 2. 并行编译：在 OpenMM 进程里没有收益

在同样条件下对比（`run_omm_default/`、`run_omm_parallel2/`）：回放 14.42 s 对 13.77 s。C 程序里看到的 47 s → 13.7 s 不能推广到 OpenMM 进程（那个进程用的是 pip 的 nvrtc，CPU 负载也不同）。

## 3. 限定候选算法 `CUEQUIVARIANCE_OPS_U1D_ALGOS`：有效（`algos/`、`time_cueq.py`）

| 取值 | 首个 Context + 首次求值 | 稳态 ms/步（3 × 300 步中位数） |
|---|---:|---:|
| 不设置 | 17.96 s | 6.511 |
| 0 | 4.37 s | 6.511 |
| 1 | 4.53 s | 6.514 |
| 2 | 4.02 s | 6.484 |
| 3 | 3.83 s | 6.531 |
| 4 | 3.76 s | 6.592 |
| 5 | 3.74 s | 6.604 |

- 首次能量在所有取值下逐位相同（−20481463.18219186 kJ/mol）。50 步 Verlet 后的能量与不设置时也逐位相同（`algos/a*.out`）。
- 取值的确切含义不清楚：0–5 和 9 都能接受、不报错；字符串里有 "Out of range for CUEQUIVARIANCE_OPS_U1D_ALGOS"。
- 2080 Ti 上 cue kernel 只占每步约 1/3，各取值的速度差别在 ±1.5% 以内。5090 上 cue kernel 占 44%，取值的影响要在 fulda 上实测后再定。

## 4. fulda 5090（2026-12-04 15:30–16:10；用户："开启"）

`fulda_algos.sh` → `out_fulda/`。7 种设置依次各起一个新进程，测首个 Context + 首次求值的耗时，以及 3 × 300 步的稳态速度：

| 顺序 | 设置 | 首个 Context + 首次求值 | 稳态 ms/步 |
|---:|---|---:|---:|
| 1 | 不设置 | 556.2 s | 1.878 |
| 2 | 0 | 338.8 s | 1.921 |
| 3 | 1 | 163.9 s | 1.922 |
| 4 | 2 | 79.3 s | 1.904 |
| 5 | 3 | 47.1 s | 1.920 |
| 6 | 4 | 17.5 s | 1.886 |
| 7 | 5 | 15.4 s | 1.887 |

**启动耗时是按运行顺序在下降，不是取值决定的。** 编译阶段抽样：python 进程 80 多秒只用了 0.5 s CPU，线程处于 D 状态、停在 `rpc_wait_bit_killable`，也就是在等 NFS 读文件。fulda 上这些库都经 NFS 按需缺页读取：
- `/home/ruigengji`（来自 192.168.1.95）：PJRT 插件 467 MB、`libcue_ops.so` 100 MB；
- `/home/canna`（来自 180）：libnvrtc 102 MB、libcublasLt 715 MB。

上面这一轮里，NFS 缓存逐次变热，与取值的影响混在一起。

**缓存热时的交替对照**（`out_fulda/warm_*`、`time_default_warm.txt`）：

| 设置 | 首个 Context + 首次求值 | 稳态 ms/步 |
|---|---:|---:|
| `U1D_ALGOS=4` | 10.05 s、9.64 s | 1.887、1.887 |
| 不设置 | 46.40 s、66.61 s | 1.893、1.893 |

首次能量逐位相同（−20481463.18219186 kJ/mol）。

**`U1D_ALGOS=4` 的正确性**（`out_fulda/check_cueq_algos4.*`、`ref_cueq_algos4.*`，判据同前）：7 帧全部通过，能量误差 ≤ 4.52e-3 kJ/mol，力误差 ≤ 3.91e-2 kJ/mol/nm。进程里没有 import jax，也没有 import torch。

## 阶段结论（第 4 节时；已由第 5 节补充）

1. **NVRTC 缓存**：不能用（执行时出错或卡死）。
2. **并行编译**：在 OpenMM 进程里没有收益。
3. **`CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**：5090 上缓存热时，启动从 46–67 s 降到约 10 s；稳态不变（1.887 对 1.893 ms/步）；正确性通过。kasuga01 上 18 s 降到约 4 s。这是未公开的变量，含义不确定，升级 cue 后需要重新验证。
4. **fulda 上剩下的大头是 NFS 冷读**（最多数百秒）。办法：启动前把这几个库顺序读一遍预热页缓存（不复制）；或者把运行期用到的库复制到 fulda 本地盘（`/home/cyanus`，约 0.6–1.4 GB，是从生产环境拷文件，需要用户同意）。

## 5. fulda 本地盘副本（2026-12-04 16:20–16:55；用户："这个可以。。。但是干之前告诉我"，看过方案后说"开干"）

- **复制**：openmm_dev_cueq 的 6 个运行库（libcue_ops、libcue_ops_jax、pip 版 nvrtc 与 builtins、cublas、cublasLt）共 1023 MB，复制到 fulda `/home/cyanus/molink_rt/cueq-ops-0.10.0_cuda12.9/`。逐个核对大小一致，来源记在 `SOURCES.txt`。复制耗时 197 s（经 NFS 约 5 MB/s）。
- **模型副本**：MACE sm_120 导出物（约 80 MB，我们自己的产物）复制到 `/home/cyanus/molink_rt/models/mace_off24m_cueq_sm120/`。其中 `cueq_plans.txt` 只把 PRELOAD/OPS_JAX 改成本地路径，其余逐字相同。PJRT 插件没有复制：它按相对路径依赖同环境里的其他 nvidia 库，而且 naive 臂冷启动只要 25 s，不是瓶颈。
- **用法**：OpenMM 进程用 `LD_PRELOAD` 先装入 shim 与本地 nvrtc/cublasLt/cublas，再设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`。见 `fulda_local.sh`。
- **验证**（`out_local/`）：另一个窗口的作业（`nve_long.py`）占着 GPU 期间，脚本等了约 20 分钟，16:42 GPU 空出后才开始。
  - 首个 Context + 首次求值：16.34、10.06、16.68 s；稳态 1.886、1.887、1.886 ms/步。
  - cue 用的 5 个库全部来自本地副本（日志里 3 个 `reuse`，2 个 `loaded`）。
  - 首次能量在第 2、3 次比第 1 次低 0.0118 kJ/mol，这是 1 个 FP32 ulp 的运行间抖动，与此前实测的噪声一致。
  - 正确性（`ref_cueq_local.*`）：7 帧全部通过，能量误差 ≤ 5.73e-3 kJ/mol，力误差 ≤ 3.41e-2 kJ/mol/nm；进程里没有 import jax，也没有 import torch。

## 第 5 节小结

在 fulda 上，用本地副本加 `U1D_ALGOS=4` 后，首个 cueq Context 稳定在 10–17 s。此前同一台机器上在 79–556 s 之间波动，取决于 NFS 缓存冷热。稳态速度与正确性不变。剩下的 10–17 s 里还包括经 NFS 读 PJRT 插件（490 MB）和 openmm_dev（180 副本）的时间。

## 下一步

两项都已由用户定下并完成：`U1D_ALGOS=4` 写进运行脚本，并在文档中醒目提示；fulda 用本地盘副本。今后在 fulda 上跑 cueq 模型，照 `fulda_local.sh` 的环境设置。
