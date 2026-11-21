# JAX MLP 第 2 步：jax_probe 在真 OpenMM 里（2026-11-19，181，2080 Ti）

依据：`docs/JAX_MLP_DESIGN.md` §4.2。用户决定（2026-11-19，逐字）："第 2 步采用 primary-context shim；生产使用以真 OpenMM 验收通过为条件。"；"力缓冲语义已经能从现有装载器约定确定：模块覆盖写满自己的 forces，宿主负责累加进 OpenMM OpenMM 闭环与 executable 加载；跨 context 阻塞的源码追查、nsys 拆分可以后排"

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§2 | 验收结果；第一次运行暴露的 stream 句柄问题 |
| `sdk/examples/jax_probe/jax_probe_module.cpp` 文件头 | 模块的排序做法（含 relay stream） |

## 0. 做了什么

| 部分 | 文件 |
|---|---|
| 导出（JAX，CPU） | `sdk/examples/jax_probe/export_jax_probe.py`：链状谐和键势，能量输出 float64[1]；`forces` / `energy` 两个输入 donate 给输出（`keep_unused=True`，不读旧值） |
| 构建期编译 | `sdk/examples/jax_probe/jaxc.cpp`：PJRT 在 GPU 上编译 → `PJRT_Executable_Serialize` → `model.pjrt`（N=64：13898 字节；N=3000：15520 字节），身份写 `model.pjrt.json`（插件 API 0.114、设备名、sm_75） |
| 运行期模块 | `sdk/examples/jax_probe/jax_probe_module.cpp` → `build/libmolink_jax_probe.so`：create 只 `DeserializeAndLoad`，不编译；enqueue 用第 1 步实验的排序做法，输出直接写进 `abi.module` 绑定的 `forces` / `energy` |
| 验收脚本 | `sdk/examples/jax_probe/test_jax_probe_openmm.py`；`run.sh` 跑 shim 开 / 关各一次 |

插件与 OpenMM：现成构建 `projects/openmm-kokkos/build/np-20261110T155946`（没重建插件，没改插件代码），`openmm_dev` 的 OpenMM 8.5.2；shim `projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so`。生产环境只拿来运行，没装、没改任何包。

复现：
```bash
cd experiments/2026-11-19_jax_probe_openmm
bash ../../sdk/examples/jax_probe/build.sh build
JAX_PLATFORMS=cpu .../openmm_dev/bin/python ../../sdk/examples/jax_probe/export_jax_probe.py --out model_n64 --n 64   # 另 --n 3000
./build/jaxc <xla_cuda_plugin.so> model_n64/model.mlir model_n64/compile_options.pb model_n64/model.pjrt
bash run.sh    # -> shim.log、noshim.log
```

## 1. 结果（`shim.log`、`noshim.log`，第二次运行）

验收判据由 Claude 拟定（用户没给具体判据），写在脚本文件头里：
- [1] jax_probe 相对 Reference 平台 double `HarmonicBondForce` 的误差 ≤ 10 × 同精度 CUDA `HarmonicBondForce` 的误差（double 精度另设下限：相对误差 1e-4）；重复求值逐位相同。
- [2] 只带 jax_probe 跑 Langevin 5000 步，每 500 步拿坐标到 double 参照上复算，相对误差 < 1e-4；平均键长与平衡态 ⟨r⟩ 差 < 0.01 nm。

| 项 | shim 开（primary context） | shim 关（OpenMM 自建 context） |
|---|---|---|
| 模块看到的 context | `host ctx == primary` | `host ctx != primary` |
| [1] 单点（N=64、N=3000 × single / mixed / double） | 12/12 PASS | 12/12 PASS |
| 误差（N=64） | jax max\|ΔF\| 5.85e-5（max\|F\| 51.5），与 CUDA single / mixed `HarmonicBondForce` 相同 | 同左 |
| [2] 闭环 5000 步，最大相对误差 | ΔF 7.57e-7、ΔE 3.18e-7；平均键长 0.1799 nm，⟨r⟩ 0.1799 nm | ΔF 4.70e-7、ΔE 2.71e-7；平均键长 0.1789 nm |
| [3] 每步时间（Verlet，mixed，N=64 / 3000） | jax_probe 68.3 / 70.2 µs，`HarmonicBondForce` 11.1 / 12.1 µs → **多约 57–58 µs/步** | jax_probe **4496 µs**，`HarmonicBondForce` 10.4 / 11.8 µs |
| create 时间（首次 / 之后） | 插件 dlopen 59 / 0 ms，client 53 / 约 10 ms，**反序列化 9 / 约 6 ms**，参数上传 1–2 ms | 插件 264 / 0 ms，client 67 / 约 8 ms，反序列化 10 / 约 5 ms |

- executable 加载：运行期只做 `PJRT_Executable_DeserializeAndLoad`，每次 4–11 ms；运行期进程不 import jax、不编译。
- shim 关时结果对，但每步 4.5 ms，是开 shim 的约 65 倍（第 1 步实验看到的"CPU 被卡在 CreateView 里"）。shim 开时 XLA 打一条 `cuda_context.cc:141 The primary context is active and has a different flag set (1) than the desired flag set (0)`（shim 把 OpenMM 的 flags 设到了 primary context 上），没有影响结果。
- **按上面的判据，shim 开时第 2 步验收通过。** 判据由 Claude 拟定，用户 2026-11-19 对"这套判据在 2080 Ti 和 5090 上都通过了，算不算你说的'真 OpenMM 验收通过'？"答"可以"（与 fulda 那次一起认可），即验收通过、满足用户"生产使用以真 OpenMM 验收通过为条件"。

## 2. 第一次运行发现的问题（`run1_shim.log`、`run1_noshim.log`）

1. **OpenMM 交给模块的 stream 是 legacy 默认 stream（句柄 0）**：第二次运行的日志 `first enqueue: OpenMM stream handle (nil)`。第一版模块把这个句柄直接交给 PJRT 的 `wait_stream`。
   - shim 关：单点 PASS，但闭环里力从第 500 步起就差 3.8e-2（相对），最高 0.375，链被拉散（平均键长到 5.3 nm）。
   - shim 开：全过（OpenMM 的默认 stream 就是 primary context 的默认 stream）。
   - 修法：输出侧改为 PJRT `wait_stream` 等在模块自己建的非阻塞 relay stream（宿主 context 里）上，再 event 让 OpenMM stream 等。修后 shim 关的闭环误差 4.7e-7。
   - 能区分对错的检查：同一脚本、同一 shim 关条件，模块只改这一处，闭环从 FAIL 变 PASS。PJRT 收到句柄 0 时实际排在哪个 stream 上，没查（推断见"未确认"）。
2. **我写的键长判据错了**：第一版要求平均键长 ≈ r0（0.15 nm）。三维键长分布有 r² 雅可比，平衡态 ⟨r⟩ = 0.1799 nm（数值积分，σ = √(kT/k) ≈ 0.05 nm）。第一次 shim 开的 0.1814 nm 实际是对的。改成与精确 ⟨r⟩ 比，容差 0.01 nm（约 5 倍均值标准误）。第一次 shim 关的 1.19 nm 在新判据下照样 FAIL。

## 3. 没做 / 局限

- 只在 2080 Ti、OpenMM 8.5.2（`openmm_dev`）上测；没测 `openmm_8.6_dev`、5090。
- 模型是玩具（链状谐和键，固定键表），没接 `neighbor_pairs`（§4.2 已标"与设计稿不同"）。
- 没测：checkpoint / 续跑、同一 Context 里两个 jax_probe、minimize 时 CPU 兜底路径（`HostCalcMOLINKForceKernel`）、多 GPU。
- 57 µs/步里 CPU 调度和 GPU 执行各占多少没拆（nsys 用户说后排）。

## 未确认（Claude 推断）

- PJRT 收到 stream 句柄 0 时，把等待排在它自己当前 context（primary）的默认 stream 上，所以 shim 关时 OpenMM 的 stream 没被约束。
- 每步固定开销约 57 µs 主要来自 PJRT 的 host 端调度（3 个 view + execute + 2 次 wait_stream + 销毁 5 个 buffer 句柄），因为 N=64 与 N=3000 几乎一样；没测。
