# 归约层三处修复 — 2026-12-23

来源：用户 12-23 贴来的复核意见。三条都在旧代码上复现过（先写测试，3 项失败），修后通过。

| 问题 | 原因 | 修法 |
|---|---|---|
| `energy_matrix` 里一个 Hamiltonian 的 NaN 污染别的 | 按整列筛模块：只要有一个 Hamiltonian 用到，全部都乘，0 × NaN = NaN | 每个 Hamiltonian 只乘自己权重不为 0 的模块 |
| `parameter_derivative` 对 U = λ·E(λ) 少算 λ·dE/dλ | 重名检查跳过了以 λ 为权重的模块自己 | 报错；要这个导数用 `molink.forces.states`（差分）。同时：常数权重为 0 的模块能量是 inf 时不再得到 NaN；只观测的模块自己的参数不再误报 |
| 同一 force group 几项统计同时选中，NPZ 只剩最后一项 | 键只按 force group 区分 | 键前缀改为 `group<g>/<统计名>/`，同组同名的加 `#2`；NPZ 与 `deviation.csv` 都写统计名（CSV 加在最后一列） |

`molink run` 的组合配置每个 force group 只建一项统计，所以第三条在 `molink run` 的输出里没有发生过；自己用 `module_graph` 声明几项统计时才会。

验收（180，2080 Ti，插件 `20261222r`）：`check.py`（真实插件，CUDA 与 Reference）6 项通过；原归约层验收 45 项、委员会 pair 端到端 4 项重跑通过。单元测试 MOLINK 392 passed。输出在 `out/`。
