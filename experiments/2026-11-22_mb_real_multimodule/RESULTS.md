# M-B 真实多模块冒烟：KERNELCRAFT 模块 + ost_geom_bias 挂同一个 MOLINKForce（2026-11-22，180 RTX 2080 Ti）

设计稿 `docs/MULTI_MODULE_FORCE_DESIGN.md` §4（A2 正确性、A3 模块隔离、A5 中途改参数）。
用户 2026-11-22："你可以动m-b了还是咋说 可以动了吧"。
来由：11-20 的 M-B 验收（`experiments/2026-11-20_mb_impl/RESULTS.md`）只用了 `abi_probe`；openmm-ES 窗口 11-22 说，目前能凑出来的真实多模块
只有"KERNELCRAFT 模块 + ost_geom_bias 挂同一个 Force"（新原语 1120-09～13 还没写）。

## 做法

`mb_real.py`、`run_180.sh`。DHFR（openmmtools JAC，PME 0.9 nm，HBonds）。同一个 Context 里三个 MOLINKForce：

| group | 内容 |
|---|---|
| 1 | 一个 Force、两个模块：模块 0 = `build/kc_module-dev/libkernelcraft_module.so`（8 distance + 8 contact，fused 计划，同 M-D 第一段，16 个全局参数）；模块 1 = openmm-ES `build/molink/libost_geom_bias.so`（0.8.10，04:22 构建），配置、22 个全局参数、2 张邻居表用 `copy_module` 从 group 3 的 Force 原样拷来 |
| 2 | 只挂 KERNELCRAFT 模块的 Force（同一计划、同名全局参数） |
| 3 | openmm-ES `PathAMolink` 建的 ost_geom_bias Force：复杂负载那套 CV（hydration 7023 水氧 × 256 溶质重原子、q6 全部 7023 水氧、PATHMSD s / z 80 CA × 20 帧、4 个 coordination、三层 combine，共 11 个 CV），harmonic 静态偏置，hydration / q6 开邻居表，去掉 MetaD |

- 插件 `projects/openmm-kokkos/build/mb-20261120T163052`；Python 用 180 本地的 openmm_dev 副本。
- 判据（A2，K = 2）：group 1 与 group {2,3} 的力逐位相同，能量差 ≤ 2 个 double 末位。同时报告 group {2,3} 自身重复算的差（KERNELCRAFT 内部 double atomicAdd，可能不逐位），只作读数。
- 情形：初始；Langevin 200 步；`setParameter`（KERNELCRAFT 的 `kd0` ×3、ost_geom_bias 的 `h_kappa_hyd` ×4）后下一次力评估生效；读 checkpoint；再 100 步。mixed、double 各一个 Context。

## 结果（`runs/20261122T045224/`，04:52–04:53，exit 0）

| 精度 | 情形 | 能量差 | 力分量不同数 / 70674 | 重复算 |
|---|---|---|---|---|
| mixed | 初始、200 步、setParameter、读 checkpoint、再 100 步（5 处） | 都是 0 | 都是 0 | 能量差 0、力 0 处不同 |
| double | 同上 5 处 | 都是 0 | 都是 0 | 同上 |

- `setParameter` 两个模块都在下一次力评估生效（mixed：KERNELCRAFT 70.535 → 71.213，geom 29.750 → 100.490，合并 Force 100.285 → 171.704；double 同样）。PASS。
- 每个 Context 建立约 17 s（含 openmm-ES 的 torch 读数构造）。

## 结论

两个不同来源的真实模块（KERNELCRAFT 计划模块、openmm-ES 的 ost_geom_bias 带两张邻居表）挂在同一个 MOLINKForce 上，
与各挂一个 Force 相比，能量和力在 mixed / double 下逐位相同；两个模块各自的全局参数改了都在下一次力评估生效；读 checkpoint 后照旧一致。

## 没做

- single 精度、5090（这次只在 180 的 2080 Ti 上跑）。
- 两个模块声明同一张邻居表的去重（这次只有 ost_geom_bias 用邻居表；去重在 11-20 用 `abi_probe` 验过）。
- 性能（这是正确性冒烟，不计时）。
- 改表（ost_geom_bias 的静态偏置没有表；改表在 11-20 用 `abi_probe` 验过）。

## 过程记录

前两次启动没跑到建 Force：
1. 04:49：脚本漏把 `/home/ruigengji/molink` 加进 `sys.path`，导入 openmm-ES 时报 `No module named 'molink'`（R5 之后 openmm-ES 依赖 `molink.runtime`）。已修。
2. 04:49:55：openmm-ES 04:49:42 刚改完 `backends/torch/steinhardt.py`，180 上导入的是旧版本，TorchScript 按行号读到的是新文件，报
   `Only a single generator is currently supported`（openmm-ES 窗口的解释，本窗口没核实原因）。对方确认文件之后没再改，
   180 上 grep 到新版本的 `_near_local` 后重跑，即上面的结果。
