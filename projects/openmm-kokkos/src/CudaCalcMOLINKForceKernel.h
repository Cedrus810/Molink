#ifndef OPENMM_MOLINK_CUDACALCMOLINKFORCEKERNEL_H_
#define OPENMM_MOLINK_CUDACALCMOLINKFORCEKERNEL_H_

/* CUDA 平台的 CalcMOLINKForceKernel: MOLINKForce 的公共层(docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。
 * 由 P1 的 CudaCalcKokkosForceKernel 拆出: 计算部分移入后端(backends/), 这里只留接 OpenMM 的部分。
 *
 * 数据通路(零复制, kokkos 设计文档 §2.2): 后端经 MolinkCudaBindings 直接包 OpenMM CudaContext 的
 * posq(+mixed 的 posqCorrection)、atomIndex、getLongForceBuffer()、energyBuffer; 参数是 OpenMM CudaArray
 * (numAtoms x numParams, 按用户原子索引), 随 OpenMM context 生灭。
 *
 * 执行(P0-3 结论的 CONDITIONAL 路线, openmm_kokkos/results/P0-3/kasuga01/CONCLUSIONS.md):
 *   Kokkos 每次 CUDA 调用前 cudaSetDevice, 只能运行在 primary context(B3), 也不能挂到 OpenMM
 *   的 stream 上(C1, OpenMM 用其 context 的 NULL stream)。因此 Kokkos 用自建 stream, 与 OpenMM
 *   stream 之间双向 event 桥接(X1/X2), 全程不阻塞 host:
 *     OpenMM stream: record ommEvent -> Kokkos stream: wait ommEvent, 后端 launch, record kokkosEvent
 *     -> OpenMM stream: wait kokkosEvent
 *   每次进入 Kokkos/runtime 调用前后保存并还原线程的当前 context, 以免破坏 OpenMM 的 context 栈。
 *
 * 2026-11-02(docs/MERGE_KOKKOS_PLAN.md §3.5): 后端 usesOpenMMContext() 为 true 时不走上面的桥接, 在 OpenMM context
 * 里直接排在 OpenMM 当前 stream 上(abi.tool_s; DHFR mixed 每步额外开销 +281 -> +5.5 µs)。
 */

#include "MOLINKKernels.h"
#include "MOLINKForce.h"
#include "backends/MolinkCudaBackend.h"
#include "kokkos/KokkosLifetime.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/internal/ContextImpl.h"
#include <Kokkos_Core.hpp>
#include <memory>
#include <vector>

namespace OpenMM {

class CudaCalcMOLINKForceKernel : public CalcMOLINKForceKernel {
public:
    CudaCalcMOLINKForceKernel(std::string name, const Platform& platform, ContextImpl& context);
    ~CudaCalcMOLINKForceKernel() override;
    void initialize(const System& system, const MOLINKForce& force) override;
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override;
    void copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) override;
    int checkModuleStatuses(ContextImpl& context) override;
    std::string replaceModule(ContextImpl& context, const MOLINKForce& force, int module) override;
    std::pair<std::string, std::string> getModuleState(ContextImpl& context, int module, bool withData) override;
    void setModuleState(ContextImpl& context, int module, const std::string& format, const std::string& data) override;
    std::string getModuleInfo(ContextImpl& context, int module) override;
    std::string getModuleTimings(ContextImpl& context, bool reset) override;
    std::vector<double> getModuleQuantity(ContextImpl& context, int module, const std::string& name) override;
    void setObserving(bool on) override;

private:
    void uploadParameters(const MOLINKForce& force, int first, int last);

    CudaContext& cu;
    int numAtoms;
    int numParams;
    bool periodic;
    std::unique_ptr<MolinkCudaBackend> backend;
    bool kokkosAcquired;  // 只有 Kokkos 后端(非 usesOpenMMContext)才初始化 Kokkos
    // 按计划执行时的任务下标序列(M4); 空 = 后端手写顺序。
    std::vector<int> taskOrder;
    // (N, numParams), 按用户原子索引(非内部行序)。宿主副本供局部更新。
    CudaArray params;
    std::vector<double> hostParams;
    // 全局槽: 当前值(未绑定的槽为槽默认值)与绑定的 Context 参数名(前 globalNames.size() 个槽)。
    std::vector<double> globalValues;
    std::vector<std::string> globalNames;
    // 模块权重(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md): 常数与 Context 参数名; 全部为 1 时 weightConstants 为空
    std::vector<double> weightConstants, weightValues;
    std::vector<std::string> weightNames;
    bool observing = false;
    // 表(仅 "abi.module", docs/ABI_MODULE_LOADER_DESIGN.md §2.9): 全部表首尾相接; 至少 1 个元素, 免得 CudaArray 大小为 0。
    CudaArray tables;
    std::vector<double> hostTables;
    size_t numTableValues;
    // hostTables 是设备上 tables 的完整镜像(只有 uploadParameters 写 tables)。第一次整体上传; 之后每张表只上传与镜像
    // 逐位不同的那一段 [首个不同, 末个不同](2026-11-27 B6)。
    bool tablesUploaded = false;
    // "abi.module" 各模块在 params / tables / globals 里的位置(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3); 模块 0 在最前。
    MolinkModuleLayout layout;
    // Kokkos 侧(primary context): 自建 stream、其上的执行实例、完成 event。
    cudaStream_t kokkosStream;
    cudaEvent_t kokkosEvent;
    std::unique_ptr<Kokkos::Cuda> exec;
    // OpenMM 侧(OpenMM context): 标记"OpenMM 已排队工作"的 event。
    CUevent ommEvent;

public:
    // 异步执行(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md): 本 Force 的侧流、fork / join 事件、私有力 / 能量缓冲。
    // post-computation 归 OpenMM context 所有, 经共享状态访问; kernel 析构时把 alive 置 false(同 NeighborPostCheck)。
    struct AsyncState {
        bool alive = true;
        bool pending = false;  // 本轮已分叉、还没汇合
        bool includeForces = false, includeEnergy = false;
        CudaContext* cu = nullptr;
        CUstream side = nullptr;
        CUevent fork = nullptr, join = nullptr;
        // 私有缓冲的设备地址; 缓冲本身(asyncForces / asyncEnergy)归 kernel, 随 kernel 释放, post-computation 只在 alive 时用。
        void* forces = nullptr;  // 64 位定点, 3 x paddedNumAtoms, 布局同 OpenMM 力缓冲
        void* energy = nullptr;  // 8 字节; 按 energyBuffer 的元素类型(double 或 float)使用
        int numAtoms = 0;
    };

private:
    std::shared_ptr<AsyncState> async;  // 空 = 同步(默认)
    CudaArray asyncForces, asyncEnergy;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_CUDACALCMOLINKFORCEKERNEL_H_*/
