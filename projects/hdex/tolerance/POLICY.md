# 容差策略（计划 D7）

每条判据先实测噪声，阈值不比噪声紧，同时要能抓住缺陷注入。三个数都写在这里。

| 判据 | 用在哪 | 噪声实测值（怎么测的） | 阈值 | 缺陷注入信号 | 日期 |
|---|---|---|---|---|---|
| 通道和还原（能量） | Task 2：Σ_ch E_ch vs 原 System（Reference） | 相对 Σ\|E_ch\|：ala2 1.0e-15、DHFR 1.6e-14、PTP1B 1.4e-14（`experiments/2026-12-15_task2_probe/noise_all.log`） | 1e-12 · Σ\|E_ch\| | 一个交叉块换成 PME 网格 +4：ala2 2.9e-4（阈值 3.7e-8）、DHFR 4.7e-3、PTP1B 3.3e-3；漏一条 1–4：≫ 阈值；能量上用 ¼：交叉块差一半 | 2026-12-15 |
| 通道和还原（力） | 同上 | 相对 max\|F_0\|：ala2 2.5e-15、DHFR 2.0e-15、PTP1B 1.6e-15 | 1e-12 · max\|F_0\| | 同上 | 2026-12-15 |
| 有限差分 | Task 2：各通道沿 4 个随机方向（30 个分量）的中心差分 | ala2：步长取到不让任何对跨截断（截断处能量有跳变，跨了就差 54–541 kJ/mol/nm）；h = 4.1e-7 时最大误差 7.0e-5（ELEC[W]），与舍入模型 1e-15 · Σ\|E\| / h ≈ 9e-5 相符（`fd.log`） | 1e-14 · Σ\|E_ch\| / h + 1e-6 · \|解析值\|（实测误差 / 阈值 = 0.075） | 力误差 ≥ ~1e-3 kJ/mol/nm 即检出 | 2026-12-15 |
| 色散校正按组对拆 | Task 2：LJ_DISP 之和 vs OpenMM | 比例按自己的公式（数值积分）算，总量从 OpenMM 读，所以和恒等于 OpenMM 的值。附记：OpenMM 自己的闭式积分在 rs → rc 时有消去误差：rs/rc = 0.83 相对 3.9e-10，0.94 7.9e-8，0.99 1.6e-4（`switch2.py`） | 并入"通道和还原" | — | 2026-12-15 |
| 辅助 System 对照（θ = 0 / 单通道 / 秩 1） | Task 3：辅助 System 与原 System、直接缩放电荷的 System、线性族 U_0 + θᵀΦ_ref 比（Reference） | ala2：θ = 0 能量、力逐位相同；Φ 与参考差 1.1e-14 kJ/mol（相对 5.9e-16）；单通道变化 1.1e-18 · \|E\|；秩 1 与直接缩放电荷 能量相同、力 2.5e-16；线性族 1.5e-16（`experiments/2026-12-15_task3_probe/noise.log`） | 能量 1e-10 · \|E\|，力 1e-10 · max\|F\|；Φ rtol 1e-11 | 秩 1 漏缩放 EXC_ELEC[L]：(0.64 − 1) × 204.7 = −74 kJ/mol | 2026-12-15 |
| oracle 对 PME 交叉块 | Task 4a：直接 Ewald（NumPy）vs 极化恒等式（OpenMM Reference PME），合成 200 电荷、3 nm 盒 | δ = 5e-4：\|ΔE\| 2.0e-3（\|X\| 388）、max\|ΔF\| 7.9e-2（max\|F\| 1975）；δ = 1e-5：1.5e-5 / 2.9e-3；δ = 1e-7：1.3e-7 / 6.0e-5（`experiments/2026-12-15_task4a_oracle/probe.log`） | \|ΔE\| ≤ δ·\|X\|，max\|ΔF\| ≤ δ·max\|F\|（δ = ewaldErrorTolerance） | 去掉背景项：差 −CπQ_PQ_L/(Vα²) = 2.34（δ 5e-4）/ 1.05（δ 1e-7）；排除对镜像约定取反：差 7.08 | 2026-12-15 |
| Cross-PME GPU 对参考 | Task 4b：GPU 模块（mixed，2080 Ti，坐标 float32）的 Φ_PL 与力 vs 极化恒等式（Reference，同一套 PME 参数） | Φ 相对：ala2 ≤ 7.0e-8、DHFR ≤ 2.9e-7；力相对 max\|F\|：ala2 ≤ 6.0e-7、DHFR ≤ 1.4e-6（3 帧 / 3 帧，`experiments/2026-12-15_task4b_gpu/noise.log`）；θ = 0 时整个辅助 System 与原 System 两个 CUDA Context 的力差 3e-7 相对 | Φ：1e-5 · \|X\|；力：1e-5 · max\|F\| | φ_a/φ_b 互换：力差 114（ala2）/ 253（DHFR）；漏实空间：Φ 差 30 / 108；漏排除修正：Φ 差 187 / 543；漏背景（P +1、L −1 合成体系）：2.34（阈值 3.8e-3） | 2026-12-15 |
| Cross-PME GPU 有限差分 | Task 4b：模块能量（探针读出）沿 4 个随机方向的中心差分，ala2 P∪L | h = 1e-2 / 3e-3 / 1e-3 / 3e-4：最大误差 2.0e-2 / 6.6e-3 / 2.1e-2 / 1.1e-1（float32 坐标噪声 / h 与截断误差此消彼长，`fd.log`） | h = 3e-3 时 0.05 kJ/mol/nm | 力缺陷 ≥ 100 kJ/mol/nm | 2026-12-15 |
| HREX 交换代价 Δ | Task 5：缓存 Φ 算的 Δ vs 四次完整能量（ala2，Reference，4 态 × 4 帧，含秩 1 ELEC） | 相对 β·Σ\|U\|：最大 7.1e-16（绝对 ≤ 2.8e-11）（`experiments/2026-12-15_task5/delta_noise.log`） | 1e-11 · β·Σ\|U\| | 玩具模型里 Δ 取反：KS p 远小于 0.01/K（`tests/replica/test_toy.py`） | 2026-12-15 |
| 玩具模型统计检验 | Task 5：一维谐振子，精确重采样 + 交换 | — | 显著性 0.01（按状态 / 边 Bonferroni），KS / 二项 / χ² | Δ 符号取反被 KS 检出 | 2026-12-15 |
| NumPy 镜像对 Reference（含三斜盒） | 审查后补：合成体系，两种排除对约定 × 立方 / 强倾斜三斜盒 | 立方 ≤ 1.2e-11 kJ/mol；三斜盒力 2.8e-8（相对 1.4e-10） | 1e-8 相对 | 排除对镜像约定取反 ≥ 1e-6 相对（实测 7 kJ/mol 量级） | 2026-12-15 |
| HREX Δ（含 Cross-PME） | 审查后补：缓存 Δ vs Reference 四次完整能量，ala2 4 态 × 4 帧 | Reference 2.0e-12；CUDA double 4.2e-8；CUDA mixed 4.1e-6（平衡后坐标 ≤ 8e-6）；mixed 四总能量自身误差 1.3e-4 ～ 7.8e-4，不作参照（`delta_cuda_noise.log`） | Reference / double 1e-8 / 1e-6；mixed 1e-3 | — | 2026-12-15 |
