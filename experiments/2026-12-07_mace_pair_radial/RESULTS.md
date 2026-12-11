# MACE 径向 MLP 按对计算（`pair_radial`）：fulda 5090 计时与 kasuga01 2080 Ti 冒烟（2026-12-07）

用户 2026-12-07："继续干"。做的是 `docs/HANDOFF_2026-12-04.md`"下一轮可做的事"第 1 项（`docs/STATE.md` §4 建议先做的那项）。

## 结论（5090，fulda，2026-12-07 用户："跑 fulda"）

| 变体 | 正确性（7 帧，`fulda_ref.py`） | 3 次进程级重复的中位数（ms/步） | 相对 off |
|---|---|---|---|
| off（fulda 本地盘的 12-04 导出物） | 12-04 已通过 | 1.894 / 1.905 / 1.905（合并 1.903） | — |
| **index** | **通过**（能量误差 ≤ 5.44e-3 kJ/mol，力误差 ≤ 3.46e-2 kJ/mol/nm） | **1.782 / 1.785 / 1.787（合并 1.785）** | **0.938**（每次配对 0.937–0.941） |

- **5090 上每步省 0.117 ms，约 6.2%**，比 12-04 估计的约 0.25 ms 少。两臂各轮的取值区间没有重叠：off 1.891–1.913，index 1.774–1.795。off 与 12-04 的 A4 结果（1.914）相符。
- 协议：off 和 index 不能放进同一进程，所以每个进程只装一臂，交替各跑 3 次；每个进程照 A4 预热 500 步，再跑 10 轮 × 2000 步 Verlet 0.5 fs NVE（CUDA mixed）；设了 `U1D_ALGOS=4`，用本地盘的运行库。每段计时前 GPU 上都没有其他进程；进程里没有 import jax。
- index 首个 Context 1.8 s，从进程启动到第一个能量 3.4 s。
- 证据在 `out_fulda/`（`run.txt`、`perf_*_[123].json`、`check_index.*`、`ref_index.*`），脚本是 `run_fulda.sh`，启动 PID 记在 `pids.txt`。

## 2080 Ti 冒烟（kasuga01）

| 变体 | 正确性（7 帧，B1 判据） | 2080 Ti 冒烟计时（ms/步，各 9 轮 × 100 步的中位数） | 相对 off |
|---|---|---|---|
| off（`pair_radial` 关，即 12-03 的 `export_cueq`） | 12-03 已通过 | 6.614 / 6.662（与 concat 同进程）；6.632 / 6.670（单独进程） | — |
| concat | 通过 | 6.501 / 6.533（与 off 同进程配对） | 0.983 / 0.981 |
| **index** | 通过 | **5.700 / 5.725**（单独进程） | 约 0.86 |

- **index 省约 0.93 ms/步（约 14%）**，concat 只省约 0.12 ms/步。区别在于 concat 要把径向 MLP 输出（E × 1280 个 FP32）拼成两份写进显存，反向时还要把两半的梯度加回来；index 则交给 cue 按下标 e mod P 读取。
- 2080 Ti 上省 14%，5090 上只省 6.2%。5090 上径向 MLP 的 gemm 占比更小，所以比例不同（解释，未拆）。
- 每轮计时前 GPU 上都没有其他进程；MD 进程没有 import jax。

## 改动

`experiments/2026-12-03_mace_jax/mace_cueq.py` 新增配置项 `pair_radial`：可取 false（默认，行为不变）、`"concat"` 或 `"index"`。改动前的文件备份为同目录的 `mace_cueq.py.bak_20261207`。
- 依据：`molink/jaxmlp/export.py:101-104` 把每个无序对展开成前半 `d`、后半 `-d`，两半的对顺序和 mask 都相同。径向基、包络和径向 MLP 只依赖 r，而两半的 r 逐位相同，所以打开后只在前 P 条边上算。球谐仍对全部 2P 条边算，因为它与方向有关。
- 只在 `edge_energy` 里生效。直接调用 `forward` 时（如 `check_layers.py`）不受影响。

## 证据

1. **等价性**（`check_pair.py`，按导出器的边表排列，C2 = 15837；对比 false）：
   - CPU FP64 naive（`pair_cpu_f64_naive.log`）：concat 和 index 的能量与 false 逐位相同；力差 ≤ 7.3e-12 kJ/mol/nm（|F| 最大 13478）。
   - 2080 Ti FP32 uniform_1d（`pair_gpu_f32_u1d.log`）：能量逐位相同；力差 concat ≤ 3.4e-3、index ≤ 2.9e-3 kJ/mol/nm。FP32 相对 FP64 参照的误差本身约 3e-2，这个差比它小一个量级。
2. **OpenMM 端到端**（`smoke.sh` → `run_concat/`、`run_index/`，`mace_gpu.py` 与 `mace_ref.py` 原样使用，判据同 12-03）：两个变体的 7 帧（单点 2 个构型 + 500 步闭环 5 帧）都通过；能量误差 ≤ 1.07e-2 kJ/mol，力误差 ≤ 3.44e-2 kJ/mol/nm，与 12-03 的 off 同一量级（≤ 1.03e-2 / 3.43e-2）。首个 Context 4–5 s（已设 `U1D_ALGOS=4`）。
3. **计时**（`timing2.sh` → `timing/`）：index 的 conv_tp plan 多了一个带下标的输入，plan 结构与 off 不同。同一进程里先装 off 再装 index 时，index 被 handle 检查拒绝（`timing/run.err`："cueq handle mismatch for plan 0 … exported 0, replayed 8"）。这是 B2-5 设计的保护：一个进程只能装一种 plan 结构。所以计时分进程做：[off + concat] → [index] → [off]，重复 2 遍。`smoke.sh` 里原来的同进程三臂计时就是因为这个失败的，退出码 1；其余步骤都已完成。

## 下一步（要用户点头）

- fulda 计时与正确性已完成（见上）。
- 然后做第 2 项（收紧 C2）和第 3 项（skip_tp 按元素取权重）。
