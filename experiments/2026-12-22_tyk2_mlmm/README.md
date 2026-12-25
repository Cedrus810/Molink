# TYK2–ejm_31 的 ML/MM：体系与准备（2026-12-22）

结果见 [`RESULTS.md`](RESULTS.md)。

用户 12-22："你先准备好。。。"

- 体系：34078 个原子，TYK2 + 配体 ejm_31（32 个原子，中性）+ 水和离子。由 `<home>/cuPotential/data/tyk2_alchemical/abfe` 还原成普通 System（`prepare.py`），与原体系 λ = 1 的能量差 0.004 kJ/mol。
- 原坐标里配体半解耦，有一处 H–H 坏接触（0.115 nm），已在 CPU 上极小化（`minimize.py`），最大力 5.2e5 → 2.4e3 kJ/mol/nm。
- 配体用 MACE-OFF24 medium，其余 Amber14 / TIP3P。配体的 X–H 约束在 ML 体系里去掉了；H 质量 3 amu。
- 已核对（CPU，`cpu_check.py`）：补丁后的体系 = 全 MM − 配体内部 MM，差 0.001 kJ/mol。
- 已导出：`mace_reg`（区域版）、`mace_alone`（单独 32 个原子，对照），两者 CPU 能量相同。

## 启动（先看 GPU 空不空）

```bash
R=<repo>/experiments/2026-12-22_tyk2_mlmm
ssh <user>@<gpu-host-a> bash $R/export.sh cueq      # cuEquivariance 版导出，要 180 的 GPU；只测普通版可跳过
ssh <user>@<gpu-host-b> "cd $R; for a in compile static equil 'speed mm 1' 'speed mace_reg 1' 'speed mace_regcueq 1' nve; do bash run.sh \$a; done"
```

12-22 晚已在 host-b 上全部跑完。
