#ifndef OPENMM_MOLINK_CUDABACKEND_H_
#define OPENMM_MOLINK_CUDABACKEND_H_

/* CUDA 平台后端接口(docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。
 *
 * 公共层 CudaCalcMOLINKForceKernel 负责: context 保存/还原、与 OpenMM stream 的双向 event 桥接、
 * Kokkos 生命周期、参数数组上传、box。后端只负责在给定的 Kokkos 执行实例上排队计算, 并遵守
 * OpenMM CUDA 平台的输出协议(docs/openmm_cuda_lifecycle.md §2):
 *   - 力: 2^32 定点、截断转 long long、SoA 三面(row / row+padded / row+2*padded), 原子加进 getLongForceBuffer();
 *   - 能量: 原子加进 getEnergyBuffer()(元素类型随精度 float/double), 由平台 finishComputation 归约;
 *   - 坐标: posq 行(single/mixed: float4, double: double4), mixed 时加 posqCorrection;
 *   - 索引: atomIndex[internalRow] = systemIndex, 参数按 system 索引存放。
 * 以上内存都由 OpenMM context 持有; 后端只包非托管 view, 不分配、不释放、不缓存指针。
 */

#include "kokkos/RestraintOps.h"
#include "openmm/OpenMMException.h"
#include "openmm/cuda/CudaArray.h"
#include "molink/abi.h"
#include "openmm/cuda/CudaContext.h"
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace OpenMM {

// posq 行类型(single/mixed: float4; double: double4)。Kokkos view 需要平凡布局。
struct alignas(16) MolinkFloat4 { float x, y, z, w; };
struct alignas(32) MolinkDouble4 { double x, y, z, w; };

// CudaArray::getDevicePointer() 返回 CUdeviceptr(整型句柄), 转成普通指针供 view 包装。
inline void* molinkDevPtr(CudaArray& a) {
    return (void*) (std::size_t) a.getDevicePointer();
}

class MOLINKForce;

// "abi.module" 多个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3)在公共层共享数组里的布局。模块 0 总在最前面(偏移 0),
// 所以只有模块 0 时与以前的布局相同。下标 m 为模块号。
struct MolinkModuleLayout {
    std::vector<int> numParams;          // 每粒子参数个数 P_m
    std::vector<size_t> paramOffset;     // 在 params(double)里的起点; 块大小 N·P_m
    std::vector<size_t> numTableValues;  // 表元素数
    std::vector<size_t> tableOffset;     // 在 tables(double)里的起点
    std::vector<int> numGlobals;         // 全局参数个数
    std::vector<int> globalOffset;       // 在 globals 值数组里的起点
    size_t totalParams = 0;              // params 总长; 模块 0 的块按以前的公式 max(P_0, 1)·max(N, 1)
    size_t totalTables = 0;              // tables 总长(可为 0)
};

// 按 MOLINKForce 的模块算布局(公共层与宿主中转共用)。numAtoms = System 粒子数。
MolinkModuleLayout molinkModuleLayout(const MOLINKForce& force, int numAtoms);

// 公共层交给后端的东西, 每次 execute 现取。
struct MolinkCudaBindings {
    CudaContext& cu;
    CudaArray& params;      // (numAtoms, numParams) double, 行优先, 按 system 粒子索引
    int numParams;
    OpenMMKokkos::BoxVectors box;
    bool periodic;
    cudaStream_t stream;    // Kokkos 后端: exec 所在的 Kokkos 自建 stream(primary context); usesOpenMMContext 后端: OpenMM 当前 stream
    const double* globals;  // 宿主内存, 全局槽的当前值(MOLINKForce::getBackendGlobalSlots 的顺序); 按值传进 kernel
    int numGlobals;
    CudaArray& tables;      // 全部表首尾相接(double), 布局见 MOLINKForce 的表(§2.9); numTableValues == 0 时不用
    size_t numTableValues;
    const MolinkModuleLayout* layout = nullptr;  // "abi.module": 各模块在 params / tables / globals 里的位置
    // 异步执行(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md): scatter 的目标。nullptr = OpenMM 的力缓冲 / energyBuffer(同步, 默认);
    // 非空 = 公共层的私有缓冲(布局同 OpenMM 的: 64 位定点 3 x paddedNumAtoms; 能量 1 个元素, 类型同 energyBuffer)。
    unsigned long long* forceTarget = nullptr;
    void* energyTarget = nullptr;
    // docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md: 各模块的有效权重(宿主; nullptr = 全部为 1); observing = 连只观测的模块与统计一起算
    const double* weights = nullptr;
    bool observing = false;
};

class MOLINKForce;
class System;

// 后端在哪个 CUDA context 里发射(2026-11-02, docs/MERGE_KOKKOS_PLAN.md §3.5):
//   false(默认): Kokkos 后端。Kokkos 只能跑在 primary context(P0-3 B3), 公共层用 event 双向桥接 OpenMM stream,
//                每次力评估付两次 context 切换(DHFR mixed 实测前后各约 108 µs GPU 空等)。
//   true: 后端只用 CUDA runtime / driver API, 不调 cudaSetDevice。公共层在 OpenMM context 为当前 context 时调用它,
//         b.stream = OpenMM 当前 stream, exec 为 nullptr(不初始化 Kokkos、不建 primary context); 不桥接、不切换 context。
//         initialize 与析构同样在
//         OpenMM context 里执行, 后端分配的设备内存属于 OpenMM context。
class MolinkCudaBackend {
public:
    virtual ~MolinkCudaBackend() {
    }
    // 能否把 scatter 改写到 MolinkCudaBindings::forceTarget / energyTarget(异步执行的前提)。
    virtual bool supportsScatterTarget() const {
        return false;
    }
    virtual bool usesOpenMMContext() const {
        return false;
    }
    // 公共层 initialize 时调用一次(已在 primary context、Kokkos 存活)。默认什么也不做。
    virtual void initialize(const MOLINKForce& force, const System& system) {
    }
    // 公共层实际调用的入口: 带上 OpenMM 的 CudaContext(需要它的后端覆盖, 例如 "abi.module" 注册邻居表); 默认转给 initialize。
    virtual void initializeInContext(CudaContext& cu, const MOLINKForce& force, const System& system) {
        initialize(force, system);
    }
    // 在 exec(Kokkos 自建 stream, primary context)上按手写顺序排队全部任务; 不得同步 host。
    virtual void launch(const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) = 0;
    // ABI v1(docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md): 语义见 MOLINKForce 的同名方法。OpenMM context 为当前 context 时调用。
    virtual int checkModuleStatuses() {
        return 0;
    }
    // GPU 上没有未完成的工作时调用
    virtual std::string replaceModule(const MOLINKForce& force, const System& system, int module) {
        throw OpenMMException("MOLINKForce: replaceModule needs backend 'abi.module'");
    }
    virtual std::pair<std::string, std::string> moduleState(int module, bool withData) {
        return {};
    }
    virtual void setModuleState(int module, const std::string& format, const std::string& data) {
        throw OpenMMException("MOLINKForce: setModuleState needs backend 'abi.module'");
    }
    virtual std::string moduleInfo(int module) {
        throw OpenMMException("MOLINKForce: getModuleInfo needs backend 'abi.module'");
    }
    virtual std::string moduleTimings(bool reset) {
        throw OpenMMException("MOLINKForce: getModuleTimings needs backend 'abi.module'");
    }
    virtual std::vector<double> moduleQuantity(int module, const std::string& name) {
        throw OpenMMException("MOLINKForce: module quantity '" + name + "' needs backend 'abi.module'");
    }
    // 只排队第 task 个任务(下标对应 MOLINKForce::getBackendTasks), 供按计划执行(M4); 约束同 launch。
    virtual void launchTask(int task, const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces,
                            bool includeEnergy) = 0;
};

// 按后端名与变体创建; 未知后端或变体抛 OpenMMException(变体见 MOLINKForce::setVariant)。名字与每粒子参数个数须与 MOLINKForce.cpp 的后端表一致。
std::unique_ptr<MolinkCudaBackend> createMolinkCudaBackend(const std::string& name, const std::string& variant);

// 各后端的构造函数(由 createMolinkCudaBackend 分派)。
std::unique_ptr<MolinkCudaBackend> createKokkosRestraintCudaBackend();
std::unique_ptr<MolinkCudaBackend> createNativeRestraintCudaBackend();
std::unique_ptr<MolinkCudaBackend> createAbiToolSCudaBackend();
std::unique_ptr<MolinkCudaBackend> createAbiModuleCudaBackend();

// "abi.module" 在 create 时交给模块的 JSON(docs/ABI_MODULE_LOADER_DESIGN.md §2.4); CUDA 后端与 CPU / Reference 平台的
// 宿主中转实现(HostCalcMOLINKForceKernel)共用。
// caps 给出时(模块有 molink_module_capabilities)多写 "force_buffer"、"force_stride"(只有定点)与 "quantities" 三个键。
struct MolinkModuleCaps;
std::string molinkModuleCreateJson(const MOLINKForce& force, const System& system, int module = 0,
                                   const MolinkModuleCaps* caps = nullptr, int forceStride = 0);

// 模块自报的能力(可选符号 molink_module_capabilities, abi.h)与据此选定的力缓冲。CUDA 后端与宿主中转共用。
enum MolinkForceFormat { MOLINK_FORCE_F32 = 0, MOLINK_FORCE_F64 = 1, MOLINK_FORCE_FIXED64 = 2 };
struct MolinkModuleCaps {
    std::string text;                      // 原文; 空 = 模块没有这个符号(按 v0.1: float32 力, 只有能量)
    MolinkForceFormat format = MOLINK_FORCE_F32;
    bool virial = false, atomEnergies = false, parameterDerivatives = false;
    bool noTriclinic = false;              // 明确声明 "triclinic": false
    const char* forceBuffer() const {
        return format == MOLINK_FORCE_FIXED64 ? "forces_fixed64" : format == MOLINK_FORCE_F64 ? "forces_f64" : "forces";
    }
    size_t forceBytes(int numAtoms, int stride) const {
        return format == MOLINK_FORCE_FIXED64 ? 3 * (size_t) stride * sizeof(long long)
                                              : 3 * (size_t) numAtoms * (format == MOLINK_FORCE_F64 ? sizeof(double) : sizeof(float));
    }
};
// create 之前读能力(m = NULL), 选力缓冲(模块列的第一个认得的格式), 并核对 Force 要的维里 / 每原子能量该模块给得出。
MolinkModuleCaps molinkModuleCaps(void* library, const MOLINKForce& force, int module);
// 盒子(9 个, 行优先)不是长方体而模块声明 "triclinic": false 时抛 OpenMMException。
void molinkCheckTriclinic(const MolinkModuleCaps& caps, const double* box, int module, const std::string& path);
// MOLINKForce::getModuleInfo 的 JSON。
std::string molinkModuleInfoJson(const MolinkModuleCaps& caps, const std::string& path, bool hasCheckStatus, const std::string& config,
                                 long long generation, const std::string& stateFormat);
// 模块实例的内部状态(可选符号 molink_module_state_format / save_state / load_state; docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md)。
// 没有这些符号或 state_format 返回 NULL 时(格式, 数据)都为空。调用时模块没有未完成的工作。
typedef const char* (*MolinkLastErrorFn)(const molink_module*);
std::pair<std::string, std::string> molinkSaveModuleState(void* library, molink_module* m, bool withData, int module, const std::string& path,
                                                          MolinkLastErrorFn lastError);
void molinkLoadModuleState(void* library, molink_module* m, const std::string& format, const std::string& data, int module,
                           const std::string& path, MolinkLastErrorFn lastError);
typedef molink_status (*MolinkCheckStatusFn)(molink_module*, char*, size_t);
// 调 molink_module_check_status; 报错时返回原因文字(带模块下标与路径), 正常返回空串。
std::string molinkCallCheckStatus(MolinkCheckStatusFn fn, molink_module* m, int module, const std::string& path);

// 共享缓冲的语义契约(2026-12-16, docs/MODULE_DATAFLOW_DESIGN.md §9, P3.6)。contracts[m][buffer] = 模块 m 对该缓冲自报的
// 契约(molink_module_buffer_contract 返回的扁平 JSON 对象文本; 没有则不在表里)。对每块被读的缓冲: 消费者给了契约时,
// 生产者必须也给, 且消费者的每个键在生产者里都有、值相等(数按 1e-12 相对容差比, 字符串 / 布尔逐字比)。不满足抛 OpenMMException,
// 点名缓冲、模块、键和两边的值。CUDA 后端与宿主中转在全部模块 create 之后调用。
void molinkCheckBufferContracts(const MOLINKForce& force, const std::vector<std::map<std::string, std::string>>& contracts);  // 实验, §3.9: 与 Tool S 同一实现, 通用缓冲区名

} // namespace OpenMM

#endif /*OPENMM_MOLINK_CUDABACKEND_H_*/
