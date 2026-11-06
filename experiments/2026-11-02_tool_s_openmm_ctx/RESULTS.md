# Tool S 移到 OpenMM 自己的 context（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.5。运行目录 `runs/20261102T151911/`。`run_ctx.sh` 跑完构建与三个测试后，
在 benchmark 前的 GPU 空闲检查处中止（别的窗口的短作业占卡）；`run_ctx_bench.sh 20261102T151911` 用同一份构建补跑
benchmark / nsys / 汇总（PID 记在 `pids.txt`），每轮等 GPU 空闲再跑。无 shim。

## 为什么改（改前实测，`experiments/2026-11-02_tool_s_nsys/`）

DHFR mixed，最后 400 步中位数：Tool S 前后各 108.0 / 106.9 µs GPU 空等（OpenMM context ↔ primary context 切换），
Tool S 自身计算 32.7 µs。

## 结果

**正确性**：`test_tool_s_cuda` 121/121、`test_kokkos_force_cuda` 83/83、`test_m4_plan_cuda` 37/37；与上一次运行
（`experiments/2026-11-02_tool_s_pbc/runs/20261102T135950`，含周期体系、barostat、checkpoint）**全文 0 行不同**
（只排除计时行与路径行）。即能量、力、轨迹逐位不变。

**每步时间**（DHFR 23558 原子，mixed，LangevinMiddle 2 fs，每轮 base / 改前 / 改后 / CEF 各跑 2000 步、热身 500，5 轮交替）：

| 变体 | µs/step 中位数（min–max） | 比 base 多 |
|---|---|---|
| base | 810.11（808.40–812.88） | — |
| Tool S 改前（Kokkos gather/scatter，两 context 桥接） | 1091.41（1091.36–1092.13） | **+281.30** |
| Tool S 改后（OpenMM context） | 815.61（814.67–821.81） | **+5.50** |
| 原生 CustomExternalForce | 815.44（813.73–817.61） | +5.33 |

注意：CEF 变体只约束 1268 个原子（`restrained.txt`），Tool S 约束全部 23558 个原子，两者不是同一物理；这里只比量级。

`test_m4_plan_cuda` 里的小体系（300 原子，mixed）：Tool S 237.81 µs/step（M4 运行）→ 23.66；同一测试里还在桥接的
`kokkos.restraint` 227.56（不变）。

**nsys**（DHFR mixed，600 步，`dhfr_mixed_tool_s.sqlite`、`gaps.txt`）：
- Tool S 的 4 个 kernel（gatherKernel、harmonic_forces_kernel、reduce_energy_kernel、scatterKernel）各 601 次，全部在
  context 1（OpenMM）；context 2 只有 Kokkos 初始化的 2 个一次性 kernel。
- gather 开始时，前面的 OpenMM kernel 还在跑（"gather 前空等"中位数为 −82.5 µs，负值表示重叠，不是空等）；
  scatter 之后 0.3 µs 就接下一个 kernel。步长周期（nsys 下）797.1 µs，改前 1068.8 µs。
- 拷贝：H2D 63 次（base 55）、D2H 616（base 615）、D2D 601（同 base）、memset 4，全部与步数无关（同改前的结论）。

## 未做 / 局限

- `kokkos.restraint` 仍走桥接（Kokkos 只能跑在 primary context），每步约 +230 µs（小体系实测 227.56）。去掉它要 shim
  或改 OpenMM（§7 第 2、4 条，用户未定），或把它也改成 OpenMM context 里的普通 CUDA kernel（会失去 Kokkos 的可移植性）。
- 只在 2080 Ti 上测；单卡、单进程。
