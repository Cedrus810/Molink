# 直接跑 vs 从 checkpoint 续跑不逐位相同：定位（2026-11-27）

来由：openmm-ES（openmm-es-36 / -21）发现，0.8.20 + 204854 构建跑 G2（开 DeterministicForces，181），"直接跑 3,000 步"和"跑 2,000 步再续跑到 3,000 步"结果不同：第 2,000 步那帧 DCD 逐位相同，第 2,500 步那帧差约 2 Å（openmm-ES `experiments/2026-11-27_gpu_spline/out_v3full/ref_straight`、`ref_ref`，本窗口读过、核对过）。
用户 2026-11-27 对"要我去查这个续跑分叉的原因吗？"答"可以 告诉对面"；之后说"你直接 写 fulda  别用 180 冒"。

体系是纯 OpenMM：openmm-ES 的 PTP1B closed（system.xml + equil.pdb，48,652 原子，只读），CUDA mixed，DeterministicForces，**不挂 MOLINK，也不挂 openmm-ES**。
做法：两个 Context 同步走，每步 1 步，每步逐位比较位置（fulda 那组也比速度）。

## 1. 180 冒烟（2080 Ti，`probe_resume.py` → `result.txt`；在用户说不用 180 之前已经跑完）

Context A 从头跑 N1 步并写 checkpoint；Context B 新建后读这个 checkpoint；然后 A、B 同步走：

| 积分器 | N1 | 读回时位置相同 | 第一个不同的步 | +1 / +100 / +300 步的 max\|dx\|（nm） |
|---|---|---|---|---|
| LangevinMiddle | 500 | 是 | +1 | 6.4e-9 / 1.7e-5 / 0.032 |
| LangevinMiddle | 380 | 是 | +1 | 1.0e-8 / 2.7e-5 / 0.033 |
| Verlet | 500 | 是 | +1 | 2.9e-9 / 1.4e-6 / 7.4e-5 |
| Verlet | 380 | 是 | +1 | 2.2e-9 / 1.6e-6 / 5.5e-5 |

## 2. fulda 对照（5090，`probe_controls.py` → `controls_fulda.txt`；14:05 开跑，exit 0；跑前查过 GPU 空闲，跑前、跑完都通知了 openmm-es-21）

N1 = 500，每组 100 步，比位置和速度：

| 组 | Langevin | Verlet |
|---|---|---|
| C1 两个都从头跑 | 100 步相同 | 100 步相同 |
| C2 两个都从同一 checkpoint 新建 | 100 步相同 | 100 步相同 |
| C3 A 跑完 N1 后自己也读一遍 checkpoint，B 新建后读 | 100 步相同 | **+1 步就不同**（2.35e-9 nm） |
| C4 A 不读，B 新建后读（同 180 那组） | 100 步相同 | **+1 步就不同**（2.35e-9 nm） |

读回那一刻，各组的位置和速度都逐位相同。

## 3. 结论

- **纯 OpenMM 就能复现，与 MOLINK、openmm-ES 无关**：同样的历史（C1、C2）逐位相同；"跑过 N1 步的 Context"和"从它的 checkpoint 新建的 Context"可以从第 1 步就不同，末位级差别随后混沌放大（180 上 300 步到 0.03 nm）。这和 openmm-ES 看到的"第 2,000 帧相同、第 2,500 帧差约 2 Å"一致。
- C3 说明：已经跑过的 Context 读一遍自己的 checkpoint 也消除不了差别。所以 Context 里有某项状态影响轨迹，但它不在 checkpoint 里，读 checkpoint 也不会覆盖它。
- **还没查清是哪项状态。** 另外，Langevin 在 fulda 上 100 步没分开，在 180 上第 1 步就分开了，原因不明。
- 对验收的影响：openmm-ES 拿"续跑对续跑"做逐位对比是成立的（C2）；拿"直接跑对续跑"做逐位对比，在 OpenMM 层面就不该期望相同。

## 未确认（Claude 推断）

- 候选的隐藏状态（都没查）：
  - OpenMM 的原子重排：重排的计数或重排后的次序，checkpoint 不完全保存；
  - mixed 精度下坐标的内部表示：posq 的折回、posCellOffsets、posqCorrection 的拆分方式；
  - 邻居表的重建时机。
- 要定位，可以读 OpenMM 36a30cb 的 `createCheckpoint` / `loadCheckpoint` 和 `reorderAtoms`，或者改变 N1 与重排周期（250 步）的相对位置做实验。
- 180 和 fulda 上 Langevin 表现不同：可能和卡、重排发生的时机或 N1 有关。
