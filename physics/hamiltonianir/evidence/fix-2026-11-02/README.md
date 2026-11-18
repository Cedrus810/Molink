# 验收 P1 修复复跑（2026-11-02）

`probe_acceptance.py` 与 `evidence/acceptance-2026-10-26/probe_acceptance.py` 逐字节相同（`cmp` 核对），只是放在本目录运行，结果写入本目录，10-26 的失败证据保持不动。

命令：
`JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -u evidence/fix-2026-11-02/probe_acceptance.py`

| 缺陷 | 10-26 观测 | 11-02 观测 |
|---|---|---|
| A1 JIT 参数插值 | JIT 0.625 / NumPy 1.625；A 的 x 力 +25 / −5 | JIT 1.625 / NumPy 1.625；力 −5 / −5，`matches: true` |
| A2 指纹 / 缓存串模型 | 3 个模型指纹相同；改电荷后 JIT 仍返回 −555.74 | 3 个指纹互不相同；改电荷后 JIT −1111.483648 = 参考值 |
| A3 NaN 力判 pass | `status: pass` | `status: fail` |
| A4 pass 门漏 dU/dλ | `pass_accepted: true` | `pass_accepted: false`（MISMATCH，dU/dq） |
| A5 autotuner 绕门 | 缓存 ok、重新验门被拒 | A1 修好后 jax/jit 在 λ=0.5 本身就正确（新决策也是 `ok`），这个探针**已无法区分** A5 的修复。A5 的复用规则由 `tests/unit/test_acceptance_regressions.py::test_a5_cached_choice_regated_when_lambda_changes` 覆盖：用一个只在端点算对的候选，换 λ 后命中缓存会重新验门，被拒绝并回退 |

## 第二轮（同日）：A6–A9

探针在 A6–A9 修复后**再跑一次**，覆盖了本目录的 `probe_results.json` 和 `probes.log`；A1–A5 的结果和上表一致。

| 缺陷 | 10-26 观测 | 11-02 观测 |
|---|---|---|
| A6 λ 端点 FD 越界 | λ=0 采样到 −6.06e-6，抛 HI-SEM-003 | λ=0、λ=1 都完成检查，`status: pass`（λ=0 残差 6.4e-11） |
| A7 term 名含 @ | MIR 执行 KeyError | MIR −555.741824 = 参考值 |
| A8 harmonic 溢出 | 返回非有限能量和力，没有报错 | 抛 `EvaluationError` HI-EVL-002 |
| A9 平台注册 ≠ 可用 | CUDA 无设备 → 测试 fail | 见下 |

A9 的处理：
- 测试分开三件事：平台是否注册、是否满足 float64 契约、数值 parity。只有 Context 创建失败可以 skip（理由写 OpenMM 报错），并且可以用 `HAMIR_REQUIRE_PLATFORMS` 把 skip 变成 fail；parity 部分不包任何异常捕获。
- 在 kasuga01（RTX 2080 Ti）上，CUDA/OpenCL 能真跑，结果 parity 失败：默认精度下相对能量 1.8e-6；设 `Precision=double` 后仍有约 1.8e-7（力最大约 5e-6），阈值是 1e-10。用户 2026-11-02 说明："openmm 非要最后一步 给你上一个fp64"。
- 第一版处理：adapter 只接受 {Reference, CPU}，拒绝 CUDA/OpenCL。用户 2026-11-02 要求改掉（原话："这个 修了 （理论上openmm 都是 mix啊  因为gpu只有fp32"）。
- 现行处理（`docs/semantics.md` §2a）：后端声明 `precision_policy`。Reference/CPU 声明 `float64`，按 `m1_parity_v1`（1e-10）比较；CUDA/OpenCL 声明 `mixed`，Context 设 `Precision=mixed`，按新增的 `tolerance_policies/m1_parity_mixed_v1.json` 比较；其他平台（比如 HIP，还没测过）抛 HI-CAP-003。核对过：CUDA、OpenCL 的 Context 实际 Precision 都是 `mixed`。
- mixed 容差的依据：21 个用例（10 个 parity 用例 + 11 个随机体系，n ≤ 16）实测最差值为能量 1.91e-6、力 2.09e-5（single 基本相同，double 是 1.79e-7 / 5.11e-6），阈值取约 10 倍：能量 2e-5、力 2e-4。阈值由 Claude 提出，用户 2026-11-02 确认（原话："可以"）；只适用于小体系，体系变大要重新标定。

完整测试套件：`JAX_PLATFORMS=cpu .../python -m pytest -q -p no:cacheprovider` → **170 passed**，0 failed，0 skipped（kasuga01）；其中 platform parity 的 Reference、CPU、CUDA、OpenCL 四个用例都真跑并通过。

指纹改为 v2 之后，`cache/jax_compile/` 和 `cache/autotune/` 里的旧 key 不会再命中（旧文件没有删除）。`evidence/m3/pass_provenance.json` 等旧证据里的 IR 哈希是按 v1 算的，**本轮没有重新生成证据**。
