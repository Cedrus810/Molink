# Tool S 零拷贝检查（nsys，2026-11-02，181 kasuga01，2080 Ti）

M3 的遗留项（`docs/MERGE_KOKKOS_PLAN.md` §3.2）。脚本 `run_nsys.sh`；运行目录 `runs/20261102T140743/`（`.nsys-rep`、`.sqlite`、`*_stats.csv`、`summary.txt`）。
口径同 P1-4（`projects/openmm-kokkos/results/P1-4/CONCLUSIONS.md` §2）：DHFR（23558 原子）mixed，100 步热身 + 500 步，共 600 步；`bench_kokkos_force` 新增 `tool_s` 变体（全体原子挂 `MOLINKForce("abi.tool_s")`，参考位置 = 初始坐标）。无 shim。跑前负载 2.6 / 80 线程，GPU 空闲。

## 结果：力路径每步 0 次拷贝

| 拷贝 | base | + Tool S | 差 |
|---|---|---|---|
| H2D | 55 次 17.39 MB | 68 次 19.09 MB | +13 次 +1.70 MB |
| D2H | 615 次 | 616 次 | +1 |
| D2D | 601 次 | 601 次 | 0 |
| memset | 0 | 8 次 1.52 MB | +8 |

若力路径每步有拷贝，差值应 ≥ 600。Tool S 的 4 个 kernel（gather、`harmonic_forces_kernel`、`reduce_energy_kernel`、scatter）各执行 601 次，说明路径每步都走了。

**+13 次 H2D 按大小拆（sqlite `CUPTI_ACTIVITY_KIND_MEMCPY`）**：

| 大小 | 次数差 | 对应 |
|---|---|---|
| 565392 B | +1 | 参数数组 23558 × 3 × 8 B，初始上传 |
| 377344 B | +3 | `posCellOffsets` 设备副本：padded 23584 × 16 B。预期：初始 1 次 + 600 步里 reorder 2 次（约每 250 步） |
| 4 / 8 / 128 B | +1 / +4 / +4 | 小拷贝，来源未逐一核对（Kokkos 初始化或模块内部的一次性操作） |

注意：OpenMM 自己的 `posq` 上传也是 377344 B（base 里有 8 次），所以"+3 次是 offsets 上传"是按次数与预期吻合推断的，没有按调用栈逐条核实。不论来源，这 13 次与步数无关。

**+8 次 memset**：都是一次性分配初始化——282696 B × 2（模块的 pos / forces，23558 × 12 B）、377344 B × 1（offsets 设备副本）、8 B × 1（能量）、278528 B × 2 与 8192 B × 2（未逐一核对）。

## 顺带看到的（不是基准）

单次运行：base 896.9 µs/step，+Tool S 1134.2 µs/step（+237 µs）。与已知的"两 context 桥接每次力评估约 216 µs"量级相同（P1-4 §3/§4），没有重复测量，不作为性能结论。
