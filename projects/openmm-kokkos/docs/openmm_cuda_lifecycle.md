# OpenMM CUDA 平台 Context/Stream/Buffer 生命周期勘察(T-002 / P0-2)

> **依据来源**(CONSTRUCTION_PLAN §1 允许的三类): ① `openmm_dev` 头文件; ② `libOpenMMCUDA.so` 符号表与内嵌 NVRTC kernel 源(nm/strings, 2026-10-26 现场取证); ③ 上游 8.5.2.dev 对应 revision `36a30cb` 的公开源码(GitHub raw)。
> **版本**: 2026-10-26 · 勘察完成度: 静态部分完成; 标注 [GPU] 的项待 P0-3 实机验证。

## 1. 对象生命周期总表

| 对象 | 创建点 | 销毁点 | 跨 step 复用 | 失效/重置时机 |
|---|---|---|---|---|
| `CUcontext` | `CudaContext` 构造函数, `cuCtxCreate`(符号实测 `cuCtxCreate_v2`; 上游源码 CUDA>=13 走 `cuCtxCreate` 新签名)。flags = `CU_CTX_MAP_HOST` + `SCHED_SPIN`(或 `SCHED_BLOCKING_SYNC`) | `~CudaContext` 最后一步 `cuCtxDestroy`(符号 `cuCtxDestroy_v2`); 此前 `popAsCurrent` | 全 context 生命周期 | **链接 context**(`originalContext != NULL`)不 create/destroy, 共享上级 context |
| 当前 context 栈 | 平台用 `cuCtxPushCurrent/PopCurrent/SetCurrent`(符号在案)管理每线程 current | — | — | `pushAsCurrent()/popAsCurrent()` 成对出现在需要直接 driver 调用的区段 |
| Queue/stream | 构造函数建 `defaultQueue`(`CudaQueue(0)`); `getCurrentStream()` 委托 current queue; 额外队列走 `createQueue()` | 随 `~CudaContext` | 每步复用同一条 | **无内建 copy stream**(8.5.2.dev); 多 stream 属上层(Integrator/插件)自建 |
| `posq` | 构造函数: single/mixed=`float4`, double=`double4`; 尺寸 `paddedNumAtoms`(TileSize 向上取整) | 随 context | 每步复用, **不重新分配** | reorder 时整块 `upload(newPosq)`(设备指针不变, 内容重排); 精度切换=context 重建 |
| `posqCorrection` | 构造函数, **仅 mixed 精度**(`float4`, `paddedNumAtoms`) | 随 context | 同 posq | 同 posq; single/double 下 `getSize()==0`(P1 kernel 以此判 mixed) |
| `force`(访问器 `getForce()` / `getLongForceBuffer()`; **`getForceBuffers()` 在 CUDA 平台无条件 throw "CUDA platform does not use floating point force buffers"**, 见 `CudaContext.h` L248-250; 2026-10-28 更正) | 构造函数: `long long`, 尺寸 **`paddedNumAtoms*3`**, SoA 三分量面 | 随 context | 每步复用 | **每步 autoclear**(`addAutoclearBuffer(force...)` 在力评估前清零)。**8.5.2.dev 无多缓冲、无 reduceForces**——`numForceBuffers` 在 CudaContext.cpp 不存在 |
| `atomIndexDevice`(设备) | 构造函数: `int[paddedNumAtoms]`, 恒等映射初值并 upload | 随 context | 每步复用 | reorder/resetAtomOrder 时重新 upload |
| `atomIndex`(宿主) | `ComputeContext` 成员 `std::vector<int>` | — | — | 与设备数组同步 upload |
| pinned buffer | 构造/initialize 分配 | `~CudaContext` 中 `cuMemFreeHost(pinnedBuffer)` | 每步复用 | — |
| force 的 utilities(bonded/nonbonded/integration/expression) | `initialize()` | `~CudaContext` 先于 context 销毁删除 | — | — |

## 2. 关键协议(独立取证)

### 2.1 力缓冲(内嵌 kernel 源, `strings libOpenMMCUDA.so` L17102-17104, L18021-18025, L17310)

```c
__device__ inline long long realToFixedPoint(real x) {
    return static_cast<long long>(x * 0x100000000);
}
// 原生 bonded kernel 写法:
forceBuffers[index]                    += realToFixedPoint(force.x);
forceBuffers[index + PADDED_NUM_ATOMS]   += realToFixedPoint(force.y);
forceBuffers[index + 2*PADDED_NUM_ATOMS] += realToFixedPoint(force.z);
// 非bonded kernel 写法(atomicAdd 版, 同一布局):
atomicAdd(&forceBuffers[atom], static_cast<unsigned long long>(realToFixedPoint(force.x)));
```

**结论**: 单数组 `long long[3*padded]`、SoA 三面、2^32 定点、截断转 `long long`、直接 atomicAdd——**P1 的 `CudaCalcKokkosForceKernel` 与此逐条一致**(写 buffer 0 的唯一数组, 即整个数组)。

### 2.2 atomIndex 方向(上游 `ComputeContext.cpp` @ 36a30cb, `reorderAtomsImpl`)

```cpp
int oldIndex = mol.offsets[molBins[i].second] + atom;
int newIndex = mol.offsets[i] + atom;
originalIndex[newIndex] = atomIndex[oldIndex];   // 沿袭原 system 索引
...
atomIndex[i] = originalIndex[i];
getAtomIndexArray().upload(atomIndex);           // 先 upload
...
for (auto listener : reorderListeners) listener->execute();  // 后回调 listener
```

**结论**: `atomIndex[internalRow] = systemIndex`。**ReorderListener 在设备 upload 之后被调**。P1 kernel 按内部行读设备端 `atomIndex` 再查参数——reorder 时设备数组内容自动更新、view 指针不变, 天然安全; listener 仅在需要重绑**宿主侧缓存**时才必须动。

### 2.3 每步时序( forces 评估, 与 P1 相关的骨架)

```text
step 开始
  → autoclear: force 数组清零(以及其它注册的 autoclear 缓冲)
  → [ForceImpl::calcForcesAndEnergy 链] 各力 kernel(含我们的 CalcKokkosForce)
      · 读 posq(+posqCorrection)、atomIndex(设备)
      · atomicAdd 定点力进 force SoA 面
  → post-computations(能量并入)
  → constraints / integration
```

[GPU] autoclear 与 Kokkos kernel 的先后、以及 Kokkos launch 与 OpenMM launch 在同 stream 上的顺序, P0-3-C 实验确认。

## 3. 对 P0-3 / P1 的直接结论(指针持有与失效)

1. **全部设备缓冲由 `CudaContext`(经 `ComputeContext` 基类)持有**; Kokkos 侧只允许 unmanaged view(不分配、不释放、不深拷贝)——P1 两侧 kernel 已按此实现。
2. **指针失效只发生在 context 析构/重建**(`reinitialize`、精度切换、System 变更后的重建): 此时全部 view 必须重建。P1 kernel 的 view 每次 `execute()` 现取现包(`getPosq()` 等), 不跨评估缓存指针——重建安全。
3. **内容失效(指针不变)**: ① reorder——posq 行重排 + atomIndex 重写, 设备端映射自洽; ② autoclear——force 每步清零; ③ 参数更新——走 `copyParametersToContext`, 与 posq 无关。
4. **context 归属**: OpenMM 用非 primary 的 driver context(`cuCtxCreate_v2`), Kokkos CUDA runtime 默认走 primary context/runtime 初始化——**二者是否互见是 P0-3-B 的核心实验**, 静态勘察只能确认"存在不兼容风险", 不能替实验下结论。
   - 2026-10-28 补充(静态 + 一次实跑): Kokkos 5.2.2 在每次 kernel launch 前调 `cudaSetDevice(m_cudaDev)`(`Kokkos_Cuda_KernelLaunch.hpp` L410/520/658, `Kokkos_Cuda_Instance.hpp` L162), 而 `cudaSetDevice` 把设备 primary context 绑为当前线程 context。kasuga01 实跑插件时 OpenMM 报 "Called popAsCurrent() on a context that is not current"(`results/P1-4/test_kokkos_force_cuda_kasuga01.txt`), 与"Kokkos launch 把 OpenMM context 换成 primary"一致; 用 `cuCtxGetCurrent` 直接实测的实验 B3 已加入 `interop_experiments`。
   - 2026-10-28 **P0-3 实测坐实**(kasuga01, 两种初始化顺序): Kokkos 初始化后与每次 launch 后当前 context 均为 primary(B0/B3)。见 `results/P0-3/kasuga01/CONCLUSIONS.md`。
5'. **stream 实测**(P0-3 C1): OpenMM 8.5.2 `getCurrentStream()` 返回 0, 即 OpenMM context 的 legacy NULL stream; `Kokkos::Cuda(0)` 落到 primary context 的 NULL stream, 与 OpenMM 无序(0/65536)。下面第 5 条"external-stream 构造"路线不可行。
5. **stream**: `getCurrentStream()` 返回当前 queue 的 `CUstream`; Kokkos external-stream 构造(`Kokkos::Cuda(cudaStream_t)`)与它的兼容性由 P0-3-C 实验验证([GPU])。
6. mixed 精度全精度坐标 = `posq + posqCorrection`(上游 `getMixedPrecisionPositions` 同款组合); P1 kernel 已按此实现, [GPU] 对拍确认。

## 4. 遗留(需 [GPU] 实证)

- E1: OpenMM 的非 primary context 下, Kokkos unmanaged view 读写的指针归属(P0-3-A)。**2026-10-28 kasuga01: Kokkos(在 primary context 中)读写 OpenMM context 分配的内存正确, memcheck 0 errors。**
- E2: Kokkos 初始化(默认 primary context 路径)与 OpenMM context 的先后顺序矩阵(P0-3-B)。**两种顺序结果一致; Kokkos 始终把当前 context 换成 primary。**
- E3: external stream 上 launch 的完成语义与 fence(P0-3-C)。**包 OpenMM stream 不可行(C1); 跨 context event 双向可保证顺序(X1/X2)。**
- E4: autoclear→Kokkos atomicAdd→reduce/energy 的整体时序(实跑 P1 对拍)。
