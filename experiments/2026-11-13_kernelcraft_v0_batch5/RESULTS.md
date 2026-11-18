# KERNELCRAFT V0 批次 5:数值验证套件(2026-11-13)

## 怎么跑

```bash
PYTHONPATH=compiler /home/ruigengji/miniforge3/envs/openmm_8.6_dev/bin/python \
    -m kernelcraft.verification.oracle_harness experiments/2026-11-13_kernelcraft_v0_batch5 --drift-ps 40
```

181(RTX 2080 Ti,sm_75,驱动 580.196.07),`openmm_8.6_dev`(OpenMM 8.6.1 b399af4,Python 3.14.7),
用时 1 分 29 秒。产物:`report.json`(计划层,字节级可复现)、`measurements.json`(执行层数字)、
`env_manifest.json`(环境指纹)。容差策略 `tolerance/kernelcraft-v0/base.json` 0.1.0。

## 结果

| 证据链(04 §1) | 结果 |
|---|---|
| GPU kernel vs CPU oracle(单算子,N=27/512,PBC/真空) | 判定全过;最坏 2.7e-15(lj-512 PBC 力),容差 1e-10 |
| OpenMM 8.6.1 **Reference** vs CPU oracle(对齐子集:bond、LJ、distance bias) | 判定全过;最坏 4.3e-15(lj-512 PBC 能量)。说明 05 §3 钉死的形式(LJ plain truncation、1-2 排除)与 OpenMM 原生实现一致 |
| OpenMM 8.6.1 **CUDA** | **协议未通过,不作判定**:181 上无法加载(`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`,驱动 580);fulda 5090(驱动 615)上 Precision=double 时 OpenMM 自身 CUDA 与 Reference 差能量 ~2e-8、力至 6e-7 相对。坐标回读无损、误差不在 2⁻³² 定点网格上,**原因未查明**。按 04 §2.2 先修协议再下结论 |
| 不对齐项(分栏,不比) | cv_contact_bias(组重叠计数约定、PBC 下需 cutoff ≤ 半盒);rmsd_observer(OpenMM RMSDForce 是力项) |
| GPU 执行器 vs CPU 参考 MD(64 粒子,200 步) | 判定全过;最坏 2.8e-15(末态速度) |
| 缺陷注入基线复跑(04 §3) | NT-01…NT-09(含 06b、09a/09b)11 条全部落网、规则号正确 |
| 计划层报告字节级可复现(D-6) | `tests/verification` 同环境两次 build,report 逐字节相同,无路径/时戳/主机名 |

判定项共 55 项,全部 true。

## NVE 能量漂移(04 §1、RFC §15.3)

方法:H = kinetic_energy@t+1 + energy_total@t+1;块均值(10 块)最小二乘斜率,95% CI = t(0.975, 8) × SE;
同样 40 ps 分别用 dt 与 dt/2 跑,涨落比 σ(dt)/σ(dt/2) 作诊断(光滑势 VV 应 ≈ 4),不设阈值。

| 体系 | dt (ps) | 斜率 (kJ/mol/ps) | σ_H (kJ/mol) | ⟨H⟩ | 涨落比 |
|---|---|---|---|---|---|
| md64 PBC 全(bond+LJ+2 CV+rmsd) | 0.002 | +2.2e-4 ± 7.0e-4 | 3.5e-2 | 360.42 | **1.01** |
| | 0.001 | −1.4e-4 ± 1.0e-3 | 3.5e-2 | 360.39 | |
| md64 光滑真空(去 LJ、去 PBC) | 0.002 | +1.1e-6 ± 1.5e-6 | 2.6e-4 | 231.51 | **4.00** |
| | 0.001 | +2.6e-7 ± 3.8e-7 | 6.5e-5 | 231.51 | |

读法:
- 两个体系 40 ps 内斜率的 95% CI 都含 0:未检出系统漂移。
- 光滑真空体系涨落比 4.00:VV 的二阶精度成立,积分与执行器正确。
- PBC 全体系涨落比 1.01:H 的涨落与 dt 无关。区分性检查(同一体系的 200 步 CPU 参考 MD,
  max|H_gpu − H_cpu| ≤ 4.5e-13,所以不是执行器):
  1. 去 LJ、保留 PBC → 比值仍 0.96(σ_H 8.3e-2)→ 不只是 LJ 截断;
  2. 去 LJ、去 PBC → 比值 4.0 → 主因是 PBC。
  逐步看能量:单步 |ΔH| 中位数随 dt 缩小(5.3e-5 → 5.9e-6),但有零星大跳(0.035 kJ/mol,ΔU 与 ΔK 不抵消),
  发生时 cv_d 的原子对距离 ≈ 1.45 nm,超过半盒 1.0 nm。**推断(未逐事件证实)**:粒子对某轴分量跨过
  半盒时最小镜像翻转,力不连续(能量连续、有折点),VV 在折点处的误差只随 dt 一次降;LJ plain
  truncation 的跨 cutoff 跳变是另一来源。
- 这是测试体系与 V0 势定义的性质,不是实现缺陷:V0 只对 LJ 检查 cutoff ≤ 半盒(P107),对 CV/键的
  原子对距离超过半盒没有任何检查。是否要处理,待用户定。

## 与文档的差异 / 遗留

- OpenMM 8.6.1 CUDA 的不一致原因未查(见上)。
- `env_manifest.json` 的 `cuda_compiler` 记的是 nvcc 路径(`/opt/cuda/bin/nvcc`,CUDA 13.4),CMake 缓存里没取到版本号。
- 性能基准(p50/p95 等)属批次 6,未做。
