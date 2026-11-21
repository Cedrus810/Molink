# JAX MLP 第 2 步在 fulda（RTX 5090）上复跑（2026-11-19）

用户原话（2026-11-19）："继续 fulda上跑吧 现在应该空的？"。方法、判据与 181 那次相同：`experiments/2026-11-19_jax_probe_openmm/RESULTS.md`（判据 Claude 拟定；用户 2026-11-19 对"这套判据在 2080 Ti 和 5090 上都通过了，算不算你说的'真 OpenMM 验收通过'？"答"可以"，验收通过）。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1 | 5090 上的结果与 181 的对照 |
| `experiments/2026-11-19_jax_probe_openmm/RESULTS.md` §1、§2 | 判据、relay stream 的来由 |

## 0. 怎么跑的

- 机器：fulda，RTX 5090（sm_120），驱动 615.71.09。启动前 load 0.00，GPU 0 %、2 MiB、无计算进程（`run.txt`）。17:47:06 → 17:50:06（fulda 时钟），前台 ssh 运行，无后台进程。
- 模块与 `jaxc` 用 conda g++ 14.3 重建到 `build/`（`CXX=…/x86_64-conda-linux-gnu-c++ bash sdk/examples/jax_probe/build.sh build`；`build.sh` 加了 `CXX` 变量与 libcuda stub 路径），代码与 181 那次相同。
- `.pjrt` 在 fulda 上用 `jaxc` 从同一份 `model.mlir` 重新编：N=64 15964 字节、N=3000 23126 字节，sm_120（`jaxc_n*.log`、`model_n*/model.pjrt.json`）。181 的 sm_75 `.pjrt` 不能在 5090 上用（设计稿 §3.1：与 GPU 架构绑定）。
- 插件：原生 sm_120 构建 `projects/openmm-kokkos/build/arch-sm120-20261104`（没重建），OpenMM 8.5.2（`openmm_dev`，只运行）；shim 同 181。
- 命令：`ssh cyanus@192.168.4.199 'bash -c "set -euo pipefail && bash …/run_fulda.sh"'`。

## 1. 结果（`shim.log`、`noshim.log`）

| 项 | shim 开 | shim 关 | 181（2080 Ti）shim 开，对照 |
|---|---|---|---|
| 检查项 | 15 PASS / 0 FAIL | 15 PASS / 0 FAIL | 15 / 0 |
| 单点误差 N=64（max\|ΔF\|，三精度） | 5.85e-5，与 CUDA single / mixed `HarmonicBondForce` 相同 | 同左 | 5.85e-5 |
| 单点误差 N=3000（\|ΔE\| / max\|ΔF\|） | 6.29e-5 / 5.41e-4（`HarmonicBondForce` single 1.72e-5 / 5.41e-4） | 同左 | 3.24e-5 / 5.41e-4 |
| 闭环 5000 步最大相对误差 ΔF / ΔE | 4.36e-7 / 3.59e-7；平均键长 0.1777 nm（⟨r⟩ 0.1799） | 6.16e-7 / 4.66e-7；0.1790 nm | 7.57e-7 / 3.18e-7 |
| 每步（N=64 / 3000），jax_probe | **23.9 / 24.9 µs** | **4328.8 / 4328.8 µs** | 68.3 / 70.2 µs |
| 每步，`HarmonicBondForce` | 5.3 / 5.6 µs | 5.4 / 5.6 µs | 11.1 / 12.1 µs |
| jax_probe 多出的 | **18.6 / 19.3 µs** | 约 4323 µs | 57.2 / 58.1 µs |
| create：client 首次 / 之后 | 2741 ms / 3 ms | 2850 ms / 3 ms | 53 / 约 10 ms |
| create：反序列化 `.pjrt` | 6–91 ms | 6–102 ms | 4–11 ms |

- 5090 上 shim 开，每步比 `HarmonicBondForce` 多约 19 µs（181 是约 57 µs）；shim 关是 4.3 ms/步，约慢 180 倍。
- N=3000 的能量误差在 5090 上是 181 的约 2 倍（6.29e-5 vs 3.24e-5），仍在判据内（`HarmonicBondForce` single 的 3.7 倍）；力误差两台一样。
- client 首次创建在 fulda 上要约 2.8 s（181 约 55 ms），之后 3 ms。原因没查。
- 反序列化时间波动大（6–102 ms），文件在 NFS 上；没拆分。

## 未确认（Claude 推断）

- client 首次 2.8 s 可能是 XLA 在 sm_120 上首次初始化（如 PTX / 库的 JIT 或缓存冷），未查。
- N=3000 能量误差在两台卡上不同，可能是 XLA 在 sm_120 上生成的求和顺序不同，未查。
- shim 关时两种原子数都是 4328.8 µs/步，像是固定的时间片等待而不是计算量；未查（跨 context 阻塞的追查用户说后排）。
