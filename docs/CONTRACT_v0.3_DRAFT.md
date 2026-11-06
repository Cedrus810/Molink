# MOLINK 模块契约 v0.3 草案：设备层字段（M5）

> **状态：Claude 起草（2026-11-02），等用户审。用户说"加"之前不并入设计稿、不改契约、不改代码。**
> 对应 `docs/MERGE_KOKKOS_PLAN.md` §3 的 M5、§4 的四条。v0.3 只在 v0.2（`docs/CONTRACT_v0.2.md`）上**加**字段，不改 v0.2 已有字段的含义。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `docs/CONTRACT_v0.2.md` | 现行契约；v0.3 只在它上面加字段 |
| `docs/MERGE_KOKKOS_PLAN.md` §1.1、§3.1–§3.4、§4、§7 | 设备层已测事实、两个后端的实际做法、M5 原始四条、待用户决定的 shim 问题 |
| `projects/openmm-kokkos/docs/openmm_cuda_lifecycle.md` | 力缓冲 / 能量缓冲 / posq / atomIndex 的布局，本草案字段的依据 |
| `/home/ruigengji/openmm_kokkos/results/P1-4/CONCLUSIONS.md` | 两 context 开销、shim、PythonForce 开销与 NaN |
| `experiments/2026-11-02_tool_s_pbc/RESULTS.md` | 周期体系坐标平移，§2.4 的依据 |

## 0. 依据：用户原话

- 2026-10-29："openmm_kokkos 搬过去 剩下的暂时不管。。 那是未来计划 先把他俩 本质 俩性能调控设备融合"
- 2026-10-29："加在一起MOLINKForce  因为未来 捏到一起"
- 2026-11-02（对"要我把 M5 的契约改动写成草案给你审吗？"）："可以"

## 1. 已核实的事实（本草案只从这些出发）

| 事实 | 出处 |
|---|---|
| OpenMM CUDA 用自己 `cuCtxCreate_v2` 建的 context；Kokkos 每次 launch 都切到设备 primary context，不能挂在 OpenMM 的 stream 上 | P0-3（B3、C1）；`openmm_cuda_lifecycle.md` |
| 两 context 之间用 event 双向桥接可以保序；代价是每次力评估 GPU 空等约 216 µs（DHFR mixed）。2026-11-02 Tool S 单次运行 +237 µs/step，同一量级 | P1-4 CONCLUSIONS §3/§4；`experiments/2026-11-02_tool_s_nsys/RESULTS.md` |
| primary-context shim（`LD_PRELOAD`）让 OpenMM 改用 primary context，开销降到 +0–2 µs，但对整个进程生效：同卡所有 OpenMM Context 与 Kokkos / JAX / Torch 共用一个 context | P1-4 CONCLUSIONS §4；`MERGE_KOKKOS_PLAN.md` §1.1 |
| 力缓冲：`long long[3 × padded]`，2^32 定点、截断转 long long、SoA 三面（row / row+padded / row+2·padded），按内部行；能量缓冲元素类型随精度（float / double），由平台归约 | `openmm_cuda_lifecycle.md` §2；两个后端的实现 |
| 坐标：single / mixed 为 float4、double 为 double4；mixed 另有 `posqCorrection`；按内部行，`atomIndex[row] = systemIndex` | 同上 |
| 周期体系里 `posq` 是平移整盒长之后的坐标，平移量只在宿主侧 `posCellOffsets`；它在五处变化，其中两处不通知 reorder listener | 上游 36a30cb 源码；`MERGE_KOKKOS_PLAN.md` §3.4 |
| 现有两个后端是两种接法：`kokkos.restraint` 直接读写 OpenMM 缓冲；`abi.tool_s` 只看到 system 序的 float[3N] 坐标 / 力，gather / scatter、定点换算、平移还原都由公共层的后端代码做 | `src/backends/KokkosRestraintCuda.cpp`、`AbiToolSCuda.cpp` |
| 后端的任务与读写集、每粒子参数名现在写在 C++ 后端表（`MOLINKForce.cpp`），不在 manifest 里 | M4，`MERGE_KOKKOS_PLAN.md` §3.3 |
| PythonForce：NumPy 每步 +1.1–4.2 ms、JAX +3.1–5.2 ms；工作线程路径偶发 NaN | P1-4 CONCLUSIONS §5、`nan_debug/` |
| 校验器还只认 v0.1：`SUPPORTED_ABI = {"0.1"}`、`KNOWN_KINDS = {"force_provider"}`；v0.2 的校验器改动（`CONTRACT_v0.2.md` §7）还没做 | `molink/manifest.py:14`、`:31` |
| Tool S manifest 写的 `pbc: triclinic_minimum_image_supported_but_unused`，与 2026-11-02 之后的实际行为（runtime 还原平移、模块拿未折回坐标、不做最小镜像）对不上 | `sdk/examples/tool_s/manifest.yaml`；§3.4 |

## 2. 草案字段

### 2.1 `adapter.type` 加一种：`openmm_device`

| type | 模块看到什么 | 谁做布局换算 | 现有例子 |
|---|---|---|---|
| `native_c_abi`（v0.1 起） | 只有绑定进来的缓冲：system 序的坐标 / 力（数据类型由模块 buffers 声明），不知道 OpenMM 布局 | MOLINK 公共层（gather / scatter、定点、平移还原） | `abi.tool_s` |
| **`openmm_device`（新）** | 直接读写 OpenMM 设备缓冲（posq、posqCorrection、atomIndex、力缓冲、能量缓冲） | 模块自己，按 §2.3 的协议 | `kokkos.restraint` |

理由：两种接法的契约义务完全不同。`native_c_abi` 模块不需要知道 OpenMM 的任何事；`openmm_device` 模块必须遵守 §2.3 的输出协议和 §2.4 的坐标语义，写错了会静默算错（两个后端都踩过：P1 的力缓冲访问器、M3 的周期平移）。

### 2.2 `resources.gpu.context`：模块要在哪个 CUDA context 里跑

```yaml
resources:
  gpu:
    context: primary | openmm      # 模块的 kernel 在哪个 context 里发射
```

- `primary`：模块用 CUDA runtime API 或 Kokkos（两者都落在设备 primary context）。现有两个后端都是这一种。runtime 在 OpenMM 用自建 context 时插入 event 双向桥接（现有公共层的做法），每次力评估付约 216 µs。
- `openmm`：模块只用 driver API、在调用方给的 context 里发射，能直接排在 OpenMM 的 stream 上，不需要桥接。现在没有这样的模块。
- **契约只声明模块要什么，不决定进程用不用 shim。** shim 影响同卡所有框架，是否作为默认是 `MERGE_KOKKOS_PLAN.md` §7 第 2 条，仍待用户决定。

### 2.3 `side_effects.force_accumulation`：力和能量怎么交出去

```yaml
side_effects:
  force_accumulation: own_buffer | openmm_fixed_point
  atom_order: system | openmm_internal
```

| 值 | 含义 | 适用 |
|---|---|---|
| `own_buffer` | 写模块自有的 system 序缓冲（dtype 见 buffers），runtime 负责合并进 OpenMM | `native_c_abi` |
| `openmm_fixed_point` | 原子加进 OpenMM 力缓冲：×2^32、截断转 long long、SoA 三面、按内部行；能量原子加进能量缓冲（类型随精度） | `openmm_device` |

`atom_order` 写明模块按哪种原子序读写：`system`（runtime 已排回 system 序）或 `openmm_internal`（模块自己经 `atomIndex` 映射）。
现有 Tool S manifest 的 `force_accumulation: "write_into_own_buffer_no_sharing"` 对应 `own_buffer`；`atom_order: "openmm_order_preserved"` 对应 `system`。

### 2.4 `physics.coordinates`：周期体系里模块看到哪种坐标

```yaml
physics:
  coordinates: unwrapped | minimum_image | raw_posq
```

| 值 | 含义 | 现有例子 |
|---|---|---|
| `unwrapped` | runtime 还原整盒平移，模块拿到的 = `getState(Positions)` | `abi.tool_s`（2026-11-02 起） |
| `minimum_image` | 模块拿盒矢量自己做最小镜像，对整盒平移不变 | `kokkos.restraint` 开 periodic 时 |
| `raw_posq` | 模块读平移后的 `posq` 而不还原；只有对整盒平移不变的计算才合法 | `kokkos.restraint` 不开 periodic 时（行为同 OpenMM 原生 CEF 的裸坐标） |

理由：这是今天修周期体系时踩到的，属于"不声明就会静默算错"的一类（ARCH §5.1 要求声明周期边界与最小镜像语义）。缺省值建议 `unwrapped`（对非周期体系等价于不处理）。
同时要把 Tool S manifest 的 `pbc` 一行改成与实际一致。

### 2.5 后端任务与每粒子参数改由 manifest 提供

M4 的任务声明（id、kind、读写集）和每粒子参数名，现在写在 C++ 后端表里。建议 manifest 的 `stages` 加 `reads` / `writes`（buffer 名沿用 M4 的前缀约定 `openmm/…`、`molink/…`），另加：

```yaml
parameters:
  per_particle: [x0, y0, z0]
```

插件建 Context 时从 manifest 读这两样，后端表只留"名字 → 实现"的对应。这一条牵涉插件读 manifest（JSON 解析进 C++ 插件），工作量比 §2.1–§2.4 大，可以单独排。

## 3. 例子（两个现有后端写成 v0.3）

```yaml
# kokkos.restraint
abi_version: "0.3"
name: kokkos.restraint
kind: force_provider
timing: {policy: same_step}
physics: {result: [energy, forces], force_semantics: conservative_gradient,
          coordinates: minimum_image}          # 不开 periodic 时为 raw_posq
adapter: {type: openmm_device, framework: kokkos}
resources: {gpu: {device: same_as_md, critical_path: true, context: primary}}
side_effects: {force_accumulation: openmm_fixed_point, atom_order: openmm_internal}
parameters: {per_particle: [k, x0, y0, z0]}
stages:
  - {id: restraint, kind: compute,
     reads: [openmm/posq, openmm/posqCorrection, openmm/atomIndex, molink/params],
     writes: [openmm/forces, openmm/energy]}
```

```yaml
# abi.tool_s（只列与 v0.1 manifest 不同 / 新增的部分）
abi_version: "0.3"
physics: {coordinates: unwrapped}
adapter: {type: native_c_abi, framework: none}
resources: {gpu: {device: same_as_md, critical_path: true, context: primary}}
side_effects: {force_accumulation: own_buffer, atom_order: system, pbc: unwrapped_by_runtime}
parameters: {per_particle: [x0, y0, z0]}
```

## 4. 实施时要改的地方（现在不改）

| 位置 | 改什么 |
|---|---|
| `molink/manifest.py` | 先补 v0.2 的校验（`CONTRACT_v0.2.md` §7，至今未做），再加 v0.3 的四个字段；未知值报错 |
| `schemas/module-manifest.schema.json` | 同步 |
| `sdk/examples/tool_s/manifest.yaml` | `pbc` 改成与实际一致；按 §3 补字段 |
| 插件（§2.5，可后排） | 从 manifest 读任务与参数名，替代 `MOLINKForce.cpp` 后端表 |
| ARCH §5.2 | 加一段指向 v0.3 |

## 5. v0.3 不做

- shim 是否默认（`MERGE_KOKKOS_PLAN.md` §7 第 2 条）、是否改 OpenMM 让它用 primary context（§7 第 4 条）：都是用户的决定，契约只声明需求。
- JAX / PJRT 后端本身（M5 的后半，另起方案）。
- 新的数值门槛或判据：本草案没有新增任何阈值。

## 6. 待用户决定

1. §2.1–§2.4 四个字段是否并入契约（说"加"）。
2. §2.5 是否这次一起做，还是后排。

## 未确认（Claude 推断）

- 将来的 PJRT（编译后的 JAX）后端属于 `openmm_device` 还是 `native_c_abi`：取决于它能不能直接拿 OpenMM 的设备指针（DLPack 之类）。没查过、没测过。
- `CONTRACT_v0.2.md` §4.4 JAX MLP 例子里的 `python_callable` + `PythonForce` 路径：按 §1 的 PythonForce 实测，不建议用于 `force_provider`。改成什么形态，要等上一条有结论；在那之前 §4.4 的 YAML 不动。
- `context: openmm` 的模块要怎么写（只用 driver API）、值不值得支持：现在没有这样的模块，也没有测过能省多少。
