# TODO[2c]：KERNELCRAFT 编译区域对完整采样作业的贡献（2026-12-15，fulda RTX 5090）

用户 2026-12-15："好了 看看我们 项目做到那里了 继续做吧"；看过计划表后答"跑"。
任务出处：`docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §5 最后一行，以及 `docs/HANDOFF_2026-11-30.md` 下一轮第 3 条。论文 v5 第 222、437 行的 `TODO[2c]` 指的就是这一项。全程没跑 git。

## 结论

PTP1B（48,652 原子）上跑同一个完整偏置作业：100,000 步（200 ps），每 500 步提交一次偏置中心更新，每 5000 步写一个 checkpoint。作业墙钟比无偏置 base 多出的部分：

| 实现 | 作业墙钟（run） | 比 base 多 | 占 base | 稳态每步 | 每步附加 | ns/day |
|---|---|---|---|---|---|---|
| base（无偏置） | 20.97 s | — | — | 209.2 µs | — | 824.0 |
| **KERNELCRAFT 融合** | **22.10 s** | **+1.13 s** | **+5.4%** | 220.4 µs | **+11.4** | 781.8 |
| KERNELCRAFT 不融合 | 31.69 s | +10.72 s | +51.1% | 316.4 µs | +107.2 | 545.3 |
| OpenMM 原生 | 65.03 s | +44.12 s | +211.0% | 649.2 µs | +439.9 | 265.7 |

- 表中数字都是 5 轮的中位数。"比 base 多"和"每步附加"是同一轮与 base 配对相减，再取中位数。
- 5 轮的范围：融合 +1.13 ～ +1.19 s（+5.4% ～ +5.7%），不融合 +10.70 ～ +10.77 s，原生 +43.93 ～ +48.28 s。
- 三臂对拍全 PASS：三个检查点都与 OpenMM 原生的 double 参照比过能量和力，其中有两处是更新了偏置中心之后（见"正确性"）。融合与不融合的能量和力完全相同。
- 固定开销都不到 1 s，100,000 步的作业已经摊得很薄：
  - 融合臂：计划（载入标定 + export + 写计划）0.28 s，建 Context 0.35 s，比 base 的 0.31 s 多 0.04 s。
  - 进程总墙钟比 base 多 2.16 s，其中 1.13 s 是积分循环，其余是 import KERNELCRAFT（+0.4 s）、计划和建 Context。
- 与 11-23 的逐步计时（同一 20 个 CV，5090）对照：
  - 11-23 的方法：同一进程里几个 Context 配对，每轮 2000 步。结果是融合 +8.2、不融合 +102.4、原生 +439.0 µs/步。
  - 本次的方法：各臂独立进程，跑完整作业，计时包含段边界读数、参数提交和 checkpoint。结果是 +11.4、+107.2、+439.9 µs/步。
  - 两次排序和量级一致。融合与不融合各多出约 3、5 µs/步，原因没查。

## 作业设置（四臂相同）

- **体系**：openmm-ES `experiments/2026-11-22_ptp1b_system/closed`。初态取 `equil_state.xml`（1 ns 平衡后的位置、速度和盒，8 nm 正交盒），NVT。
- **积分**：LangevinMiddle，300 K，1/ps，2 fs，固定种子；CUDA mixed。
- **CV**：PTP1B C2 的 20 个，包括 8 个二面角和 12 个 cos / sin 项。定义取 `experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/cvs.json`，是 openmm-ES 解析 layer_C2 得到的原子；layer_C2.yaml 本身 12-08 起已不在。
- **偏置**：谐振 ½κ(s − at)²，κ 照 C2 取 1，二面角的差按周期折回。20 个中心都是 Context 全局参数 `at_<cv>`。
  - kcf / kcu：用 `globals_map` 绑定 `cv_torsion_bias.at`。
  - omm：在 CustomTorsionForce 或 CustomCVForce 上加同名全局参数。
- **更新**：拉伸日程。中心从初态的 CV 值线性移到 C2 中心，二面角走短弧。每个段边界提交全部 20 个参数，一个作业共 200 个版本（`bias_versions.jsonl`）。
- **runner**：MOLINK `SegmentRunner`，段长 500 步。
  - 每个边界读 20 个 CV 写进 `colvar.dat`（numpy float64，从 State 的位置算）。
  - 每 10 段写一个 checkpoint，默认异步写，写到 fulda 本地盘。
  - KERNELCRAFT 两臂登记了设备守卫标志的提交前检查（`register_commit_check`，ABI 14 模块）。
- **四臂**：
  - base：无偏置，runner 和读数与其他臂一样，没有参数提交。
  - kcf：KERNELCRAFT 融合，3 次发射。`cost.select` 用本机标定。`torsion_cse` 保持默认关。
  - kcu：不融合，22 次发射。
  - omm：OpenMM 原生，即 CustomTorsionForce（带周期折回）加上每个 cos / sin 一个 CustomCVForce。
- **构建**：`build/kc_module-abi14`、`build/kernelcraft-abi14`；MOLINKForce 用 `projects/openmm-kokkos/build/mb-20261120T163052/cuda`。Python 用 180 挂到 fulda 的 `openmm_dev` 副本（只读）。

## 交错与计时（`run_formal.sh`，`fulda_20261215T144759/`）

- fulda 启动前负载 0.06，GPU 空闲，结束时 load 1.0。时间 14:47:59 ～ 15:00:50。
- 先跑一次 check，再跑 5 轮。每轮四臂顺序用固定种子打乱（`order.txt`），每次都是全新进程：
  - 第 1 轮 kcu omm kcf base
  - 第 2 轮 omm kcf kcu base
  - 第 3 轮 kcu kcf base omm
  - 第 4 轮 base kcf omm kcu
  - 第 5 轮 kcf omm kcu base
- 进程内分阶段计时（`timing.json`）：
  - import；
  - 读体系和初态（setup）；
  - 计划（标定载入 + export + 写计划）；
  - 建 Context；
  - `runner.run` 总墙钟，包含读数、提交和 checkpoint；
  - 每个段边界的时间戳。稳态取第 2 段起各段的中位数。
- 进程总墙钟在进程外量（`process_wall.txt`）。
- 5090 的标定在 check 那次做好、写进 `calib_cache/`，5 次 kcf 作业都是载入缓存（0.13–0.93 s，第 1 轮最慢）。
- 汇总：`python summarize.py fulda_20261215T144759`，输出 `summary.json`。

各阶段中位数，方括号是 5 轮范围：

| 臂 | import | setup | 计划 | 建 Context | 第 1 段 | run | 最后 checkpoint 落盘 | 进程总墙钟 |
|---|---|---|---|---|---|---|---|---|
| base | 0.35 [0.24, 1.17] | 0.14 | 0 | 0.31 | 0.104 | 20.97 [20.91, 21.0] | 0.004 | 22.20 [22.00, 23.76] |
| kcf | 0.78 [0.71, 1.10] | 0.13 | 0.28 [0.24, 1.01] | 0.35 | 0.110 | 22.10 [22.09, 22.2] | 0.004 | 24.35 [24.11, 25.22] |
| kcu | 0.73 [0.38, 2.95] | 0.12 | 0.08 [0.02, 0.13] | 0.34 | 0.158 | 31.69 [31.68, 31.7] | 0.004 | 33.37 [32.97, 36.03] |
| omm | 0.35 [0.23, 0.41] | 0.13 | 0 | 0.47 | 0.325 | 65.03 [64.89, 69.2] | 0.005 | 66.56 [66.16, 70.92] |

单位都是 s。第 1 段是 500 步，含首次力评估。

- kcf 的计划时间多半是载入标定，export 本身 0.06–0.09 s。
- 各阶段的最大值都出在第 1 轮，比如 kcu 的 import 2.95 s。推测是冷读 NFS 上的文件，没有单独验证。
- omm 第 4 轮 run 69.2 s，比其他 4 轮多约 4 s，原因没查。

## 正确性（`--mode check`，`fulda_20261215T144759/check/`）

- **方法**：kcf、kcu、omm 分别放进同一个 mixed Context 的 force group 1、2、3，参照是 omm 在 double Context 里的结果。
- **判据**：沿用 M-D 第一段的判据（用户 2026-11-20 同意）：
  - 能量 |dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F‖；
  - 力 max|dF| ≤ 2 × |F_omm,mixed − F_omm,double|。
- 初始中心等于初态的 CV 值，偏置能量和力恰好为 0，所以没有拿它当检查点。

| 检查点 | kcf / kcu（两者相同） | omm（mixed） |
|---|---|---|
| 初态 + 日程中点的中心 | dE/上界 5.0e-4，dF/噪声 0.54 | 2.4e-3 |
| 初态 + 终点中心 | 5.0e-4，0.51 | 3.1e-3 |
| 再走 1000 步（终点中心） | 0.014，0.49 | 0.015 |

- 全部 PASS。180（2080 Ti）上同样 PASS，见 `check180_20261215T142930/`。两台机器前两处的数字相同，第三处因为轨迹不同而不同。
- runner 读数（numpy 算的 φ）与 OpenMM CustomTorsionForce 的 theta 最多差 2.2e-6 rad，核对的是二面角约定和符号。

## 文件

- `full_job.py`：驱动脚本，`--mode check` / `--mode job --arm X`。
- `run_formal.sh`：交错计时，可续跑；已有 `timing.json` 的那次会跳过。
- `run_smoke_180.sh`、`run_check_180.sh`：180 冒烟。`smoke180_20261215T142658/` 里四臂作业 rc 0；其中的 check 是第一版，初始中心下偏置为 0，除以 0 报错，作废。
- `summarize.py`：汇总脚本。
- `fulda_20261215T144759/`：正式数据。每次作业的 `colvar.dat`、`bias_versions.jsonl`、`state.json`、`identity.json` 已拷回；checkpoint 留在 fulda 本地 `/home/cyanus/molink_rt/kc_full_job/fulda_20261215T144759/`，20 个作业各留最后 1 个，每个 8 MB。

## 没做 / 边界

- 只在 5090 上做了正式计时。2080 Ti 只冒烟过（每臂 4 段），没有正式数字。
- 只是一种作业：20 个二面角类 CV，用 κ 很小的拉伸偏置，体系 48,652 原子。附加占比 5.4% 依赖 base 的速度。
- 偏置是谐振加全局参数更新，不是表偏置。可更新的表偏置（PLAN §2 第 2 条）KERNELCRAFT 还没有算子。
- 没有比较 openmm-ES 的 ost_geom_bias 臂（11-23 比过逐步时间）。
- 没有测续跑后的轨迹一致性；SegmentRunner 的续跑另有回归，见 `experiments/2026-12-07_resume_fixes/`。
