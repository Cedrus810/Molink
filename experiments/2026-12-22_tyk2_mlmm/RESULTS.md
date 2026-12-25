# TYK2–ejm_31 的 ML/MM — 2026-12-22

用户 12-22："好的host-b 试试"。体系与准备过程见 [`README.md`](README.md)。

**结论：34078 个原子的蛋白–配体体系，配体 32 个原子用 MACE-OFF24 medium，5090 上 ML/MM 跑通，能量漂移与纯 MM 同一水平。**

| host-b（5090），MACE naive 版 | 结果 |
|---|---|
| 区域模型对单独 32 个原子 | 能量差 1.5e-3 kJ/mol，力差 1e-4；区域外的力严格为 0 |
| 混合体系 = 全 MM − 配体内部 MM + ML | 能量差 3.2e-4 kJ/mol，力差 0.42（最大力 2252）kJ/mol/nm |
| 10 ps NVE（1 fs）总能量漂移 | ML/MM −1.75，纯 MM −1.15 kJ/mol/ps |

| 每步耗时 | 1 fs | 2 fs |
|---|---|---|
| 纯 MM | 0.155 ms（558 ns/天） | 0.168 ms（1028 ns/天） |
| ML/MM，MACE naive 版 | 0.717 ms（121 ns/天） | 0.735 ms（235 ns/天） |
| ML/MM，MACE cuEquivariance 版 | 0.442 ms（196 ns/天） | 0.459 ms（377 ns/天） |

| 10 ps NVE 漂移（kJ/mol/ps），cuEquivariance 版 | 1 fs | 2 fs |
|---|---|---|
| 纯 MM | −1.02 | −0.97 |
| ML/MM | −0.88 | −2.47 |

cuEquivariance 版（不带维里和每原子能量）的能量和力与 CPU 参照的对照在 `out/cueq_check_fulda.txt`。

- 出发点：极小化后纯 MM NVT 300 K 平衡 50 ps（`out/equil_fulda.txt`）。
- 力差的判据是 1e-3：float32 坐标在 8 nm 的盒子里分辨率有限，同一个模型平移一个盒矢量，力就差 1e-4–3e-4（`noise.py`）。第一版写的 1e-4 比噪声还紧，已改。

没测：更长的动力学；ML/MM 的 NPT。
