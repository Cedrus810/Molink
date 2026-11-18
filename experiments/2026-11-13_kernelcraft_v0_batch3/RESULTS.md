# KERNELCRAFT V0 批次 3:CPU oracle + CUDA kernel 单算子对照(2026-11-13)

## 测了什么

比较的量:同一构型、同一参数下,单个内建算子的能量(kJ/mol)、力(kJ/mol/nm)、
record(cv_value / rmsd)。三方:05 §3 解析式(手算值)× CPU float64 oracle
(`compiler/kernelcraft/operators/oracle/`)× GPU kernel
(`compiler/kernelcraft/backends/cuda/kernels/`)。

- oracle ↔ 解析式:`tests/oracle/test_oracle.py`(手算值、complex-step 验 F = −∇U、
  牛顿第三定律、PBC 镜像不变、RMSD 刚体/镜像/闭式)。
- GPU ↔ oracle:`tests/kernels/test_kernels.py`(N = 27 与 512,PBC 与真空;
  VV 三段对公式;能量重复运行逐位相同;越界/别名负向;错架构拒载)。

## 环境

- 构建:181(kasuga01),`/opt/cuda/bin/nvcc` CUDA 13.4(V13.4.92),cmake 4.4.5,
  `compiler/kernelcraft/tools/build_cuda.sh`;产物 `build/kernelcraft/sm_{75,86,89,120}/libkernelcraft_v0.so`,
  一架构一份,`cuobjdump --list-elf` 核对每份只含本架构 SASS、无 PTX。构建日志
  `build/kernelcraft/build.log`。
- 运行:181 的 RTX 2080 Ti(sm_75),驱动 580.196.07;fulda 的 RTX 5090(sm_120),
  驱动 615.71.09(运行前 0 % 占用、无计算进程)。Python 均用 `openmm_dev`
  (只读调用解释器,零安装)。**sm_86 / sm_89 只编译、未在对应卡上运行。**
- 5090 结果:`tests/kernels` 22 passed(3.57 s);加载库
  `build/kernelcraft/sm_120/libkernelcraft_v0.so`(编译架构 sm_120);下表各项与 2080 Ti
  同量级(差别仅 cv_contact N=27 PBC 力 5.0e-16 vs 3.7e-16、N=512 PBC 力 1.0e-15 vs 1.2e-15,
  atomic 次序不同所致),最大仍为 2.7e-15。

## 结果

```
$ openmm_dev/bin/python -m pytest compiler/kernelcraft/tests -q
136 passed, 1 skipped          # 跳过的是 jsonschema 交叉防护(环境无该库)
```

oracle:complex-step 实测 max|F + ∇U| / max|F| = 1.6e-16 – 5.0e-16(各算子 × PBC/真空)。

GPU vs oracle 实测相对差(容差 1e-10):

| 算子 | N | PBC | 力 | 能量 | record |
|---|---|---|---|---|---|
| harmonic_bond | 27 / 512 | 是 | 4.4e-16 / 1.0e-15 | 4.1e-16 / 1.2e-16 | — |
| lj_cutoff | 27 / 512 | 是 | 1.1e-15 / 2.7e-15 | 3.9e-16 / 1.8e-16 | — |
| cv_distance_bias | 27 | 是 | 0 | 0 | 0 |
| cv_contact_bias | 27 / 512 | 是 | 3.7e-16 / 1.2e-15 | 2.2e-16 / 0 | 1.9e-16 / 0 |
| (真空同量级,最大 2.3e-15) | | | | | |

RMSD 刚体运动(GPU):5.6e-16 nm。

检出力:oracle 参数改动 0.1%(LJ ε × 1.001)→ 力相对差 1.0e-3;少一个键 → 0.375;
均远超容差 1e-10。

## 读法

- 实测差 ≤ 3e-15,是容差 1e-10 的 ~4×10⁴ 分之一;差别只来自求和顺序与 FMA。
- 这只说明"kernel 按 05 §3 公式算对了单个算子"。连续 NVE 积分、trace、
  OpenMM 8.6.1 对照(`openmm_8.6_dev`)属批次 4/5,未做。
- 性能未测,也不在本批次范围。
