# TYK2–ejm_31：MM → ML/MM 的自由能校正— 2026-12-23

**2026-12-25 已跑完，结果见 [RESULTS.md](RESULTS.md)；下面是跑之前的准备记录。**

12-23 傍晚 NFS 故障，用户："那么 nfs 炸了就不测了。。。"。作业全部停掉，没有结果。

**已有**

- 溶液腿体系：6221 个原子，参数从结合态抄，配体 MM 能量两边都是 −767.8539 kJ/mol（`prepare.py`）。
- 溶液腿平衡构型：`out/equil_solvent.npz`（host-b，NPT 200 ps 盒子 3.981 nm，再 NVT 100 ps）。
- 结合态测速（host-b，cuEquivariance 版）：0.479 ms/步，取一次 11 个 λ 的能量 7 ms。
- 结合态窗口目录 `out/fe_complex/`：第 0 个窗口刚开始就停了，可以续跑。

- 溶液腿模型（2026-12-24）：180 上导出（`out/export_cueq_180.log`），host-b 上编成 `models/solvent_cueq_sm_120`。
- 两条腿在 5090 上的测速（2026-12-24，`out/timing_fulda_1224.txt`）：溶液 0.425 ms/步、取一次 11 个 λ 的能量 6.2 ms；结合态 0.481 ms/步、7.2 ms。

2026-12-25 00:16 在 host-b 上启动，01:56 跑完。先写本地盘 `<home>/molink_rt/tyk2_fe`，每个窗口跑完同步回 `out/`：直接写 NFS 时 2.5 ms/步，写本地盘 0.51。

**接着跑**（NFS 正常、GPU 空闲时）

```bash
ssh <user>@<gpu-host-b> 'bash -c "cd <repo>/experiments/2026-12-23_tyk2_fe && setsid nohup bash all.sh > out/all.log 2>&1 < /dev/null & echo \$!"' >> out/pids_fulda.txt
```

`all.sh`：两条腿各 11 个窗口 × 1 ns（2 fs），先结合态后溶液，重跑同一条命令就是续跑。按测速，纯计算结合态 47 分钟、溶液腿 41 分钟，启动和写恢复点另算。配体的 X–H 约束在全部 λ 下保留。
