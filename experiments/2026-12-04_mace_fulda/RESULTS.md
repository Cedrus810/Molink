# MACE-OFF24 medium 三臂：fulda RTX 5090 正确性与 A4 计时（2026-12-04）

用户 2026-12-04："可以 fulda启动"，看过计划表后说"跑"。启动时 openmm-ES 窗口不在线，无法事先商量；每次启动前单独查过负载，fulda 都是空闲的。

## 结论

| 臂 | 做法 | A4 计时中位数（ms/步） | 与 cueq 的比值（95% 区间） | 正确性（7 帧） |
|---|---|---:|---|---|
| **cueq** | molink JaxForce + cuEquivariance uniform_1d，FP32 | **1.914** | — | 通过 |
| naive | molink JaxForce，纯 JAX，FP32 | 6.575 | 3.439（3.433–3.445） | 通过 |
| torch | openmm-ml 1.6 + mace-torch 0.3.16（PythonForce），FP32 | 26.80 | 14.02（13.996–14.052） | 力 7 帧通过；能量 cubic 帧超限（见下） |

- 计时协议同 A4：每条臂一个 Context，同进程；预热 500 步；10 轮 × 2000 步 Verlet 0.5 fs NVE，CUDA mixed；每轮随机打乱臂的顺序；与 cueq 按轮配对，bootstrap 10000 次。
- 全部 30 段计时期间，GPU 上都没有其他进程。每条臂 10 轮的极差小于 1.3%。

## 正确性（`out/ref_*.json`，判定在 kasuga01 CPU 上做）

- 参照用 JAX FP64 naive（已证实与 mace torch FP64 逐层一致），基线用 JAX FP32 naive，都在各臂 OpenMM 读回的坐标上计算。
- 判据同 B1。能量噪声取 max（3 个 Context 的极差，5 Context × 20 次实测极差）。
- **cueq**：能量误差 ≤ 4.05e-3 kJ/mol，力误差 ≤ 3.45e-2 kJ/mol/nm（|F| 最大 13478），7 帧全部通过。进程里没有 import jax，也没有 import torch。
- **naive**：7 帧全部通过。
- **torch**：力 7 帧全部通过（≤ 3.93e-2）。能量在 cubic 帧超限：误差 4.96e-2 kJ/mol，上限 4.71e-2（2 × 该帧噪声 2.36e-2）。
  - 这个误差约为 4 个 FP32 ulp：相互作用能约 −9.9e4 kJ/mol，1 ulp ≈ 0.0118。
  - torch 臂自己在 md 构型上实测的抖动就达 4.71e-2；其余 6 帧都通过。
  - 判断是 mace-torch 自身的 FP32 舍入。判据未改，如实记录。

## 启动开销（单臂进程，`check_*`）

| 臂 | 首个 Context | 进程启动到第一个能量 |
|---|---:|---:|
| cueq | 235.6 s | 238.4 s |
| naive | 25.3 s | 27.2 s |
| torch | 16.7 s | 18.3 s |

- cueq 的大头是 sm_120 上 8 个 cue plan 的 NVRTC 编译：jaxc 里回放合计约 102 s（2080 Ti 上 14 s），每个进程首次 create 都要做一次。
- 同进程后续的 Context 不再回放，每个约 0.5 s。
- **已解决（2026-12-04 下午）**：缓存热时设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4` 可降到约 10 s；fulda 经 NFS 冷读库文件的部分改用本地盘副本后，首个 Context 稳定在 10–17 s。见 [`../2026-12-04_cueq_cache/RESULTS.md`](../2026-12-04_cueq_cache/RESULTS.md)。上表是解决之前的数字。

## nsys（`out/nsys_*`，`--cuda-graph-trace=node`，第 31 步起的稳态段）

| | cueq | naive |
|---|---:|---:|
| 每步墙钟 / GPU 忙碌 | 1.888 / 1.822 ms | 6.555 / 6.536 ms |
| cuEquivariance kernel | 0.803 ms（44.1%） | — |
| gemm | 0.769 ms（42.2%） | 2.916 ms（44.6%） |
| 其他 XLA 融合 / cub | 0.211 ms | 3.582 ms |
| OpenMM | 0.039 ms | 0.039 ms |
| dgemm | 0 | 0 |

## 每步时间构成与可砍项（2026-12-04 分析；用户："然后推理问题还有啥东西需要砍呢"）

数据来自 `out/nsys_cueq.sqlite`（cueq 臂，未设 `U1D_ALGOS`；稳态 19 步，平均每步 180 个 kernel）。分组依据：边的槽位是 31674 个（C2 15837 对 × 2 个方向），31674/64 ≈ 495，所以 grid 为 495 整数倍的 XLA kernel 归为"逐条边的计算"。这是按 grid 推断的归属，没有逐个 kernel 对回 HLO。

| 部分 | μs/步 | 占比 | 可砍的地方（收益都是估算，未测） |
|---|---:|---:|---|
| ① cue conv_tp + symmetric contraction（`mace_*`） | 803 | 44% | 31674 个边槽位里实际有效的只有约 25000–25340 个（7 帧对数 12486–12669 × 2），约 20% 是空槽、照样参与计算 → 把 C2 收紧到贴近实际 |
| ② 逐条边的 XLA（主要是径向 MLP 8→64→64→64→512/1280 及其反向） | 558 | 31% | 同样有约 20% 空槽；而且径向 MLP 只依赖距离，i→j 与 j→i 完全相同，却算了两遍 → 按"对"算一次再复制，估计省约一半（~0.25 ms） |
| ③ 其他 gemm（以原子为单位的线性层与 skip_tp） | 279 | 15% | skip_tp 的输入是 10 种元素的独热编码，10 种元素的权重全部参与运算 → 改为按元素直接取权重，估计省约 0.1 ms |
| ④ 其他 XLA（scatter、选对压实等） | 142 | 8% | — |
| ⑤ OpenMM | 39 | 2% | — |
| 合计 GPU 忙碌 | 1822 | | 每步墙钟 1888，主机与 GPU 之间约 66 μs 空隙 |

建议顺序：先做 ② 的"按对计算"（只改 `mace_cueq.py`，数学上等价）；再收紧 C2（要先统计长轨迹上的对数分布，超容量时模块会报错停下，之后要重新导出）；然后是 skip_tp。径向 MLP 改用 TF32 也可能明显提速，但这会降低数值精度，需要用户决定。①–③ 都做完，估计能从 1.89 降到约 1.3 ms/步（未测）。

## 过程中遇到并解决的问题

1. **jaxc 在 fulda 上 rc=127（"CPU ISA level is lower than required"）**：kasuga01（CachyOS）系统 g++ 编出的 jaxc 带 x86-64-v4 要求，而 fulda 的 Core Ultra 9 285K 没有 AVX-512。改用 openmm_dev 的 conda 编译器重编（`build/`），已无 ISA 要求。
2. **openmm-ml 的 `precision='single'` 对 MACE-OFF24_medium.model 报 "both inputs should have same dtype"**：模型文件里的 symmetric contraction 是固化为 FP64 的 fx 图模块。用 `make_torch_f32.py` 按配置在 FP32 下重新构造模型、载入权重（`use_reduced_cg=False`，只容许新版的 `*_zeroed` 标志缺失），在 GPU 上保存为 `torch_models/mace_off24m_f32.model`。核对：力与原版 FP64 差 2.57e-5 eV/Å；总能量差 0.59 eV，是 mace 在 FP32 下累加 E0 的舍入，所以 torch 臂取相互作用能，在 FP64 里加回 E0。
3. **在 CPU 上构造的 FP32 模型经 openmm-ml 加载后有张量留在 CPU**：改为在 GPU 上构造后保存。
4. **torch_cueq 臂（mace 官方 cuEquivariance 加速）没跑**：180 副本 openmm_dev 里没有 cuequivariance_torch。要加这条臂，需要能在 fulda 上快速 import cuequivariance_torch 的环境。
5. 前两次启动失败的输出保留在 `out_failed_0802/`、`out_failed_0831/`。第二次是冒烟步按设计拦下的（torch 臂设备问题）。

## 复现

```bash
ssh cyanus@192.168.4.199 'bash -c "cd /home/ruigengji/molink/experiments/2026-12-04_mace_fulda && setsid nohup bash run_fulda.sh > launch.log 2>&1 < /dev/null & echo \$!"'
# 判定(kasuga01):
JAX_PLATFORMS=cpu .../openmm_dev_cueq/bin/python fulda_ref.py ../2026-12-03_mace_jax/off24m out/check_<arm>.npz out/ref_<arm>.json
```
