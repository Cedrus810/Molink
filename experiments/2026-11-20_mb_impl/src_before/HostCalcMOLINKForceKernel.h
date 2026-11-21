#ifndef OPENMM_MOLINK_HOSTCALCMOLINKFORCEKERNEL_H_
#define OPENMM_MOLINK_HOSTCALCMOLINKFORCEKERNEL_H_

/* CPU / Reference 平台上的 "abi.module": 宿主中转实现(docs/ABI_MODULE_LOADER_DESIGN.md §2.10)。
 *
 * 为什么要有: OpenMM 8.5 的能量最小化(CommonMinimizeKernel::lbfgs)在 GPU 上的能量溢出 float 时, 会用同一个 System
 * 另建一个 CPU(没有则 Reference)平台的 Context 来算(evaluateCpu)。只有 CUDA 实现的 MOLINKForce 在那里建不起来,
 * minimize 就报 "does not support all required kernels"。
 *
 * 做法: 每次力评估把坐标(Reference 平台数据, system 序, 未折回)转成 float 拷到 GPU, 调同一个 C ABI 模块(标准缓冲区表
 * 同 CUDA 后端), 再把力和能量拷回宿主、加进平台的力数组。只为兜底与验证, 不求快(每次评估同步一次 host)。
 * CUDA 的 context: initialize 时记下当时的当前 context(可能是 OpenMM 的 CUDA context, 也可能是设备的 primary context),
 * 之后的上传、计算、释放都在它里面做, 保证同一份内存在同一个 context 里分配和释放。
 */

#include "MOLINKKernels.h"
#include "MOLINKForce.h"
#include "molink/abi.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include "openmm/Vec3.h"
#include <string>
#include <vector>

namespace OpenMM {

class HostCalcMOLINKForceKernel : public CalcMOLINKForceKernel {
public:
    HostCalcMOLINKForceKernel(std::string name, const Platform& platform);
    ~HostCalcMOLINKForceKernel() override;
    void initialize(const System& system, const MOLINKForce& force) override;
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override;
    void copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) override;

private:
    void uploadParameters(const MOLINKForce& force);
    void buildNeighborPairs(const std::vector<Vec3>& positions);
    void check(molink_status s, const char* what);

    int numAtoms = 0;
    int numParams = 0;
    bool periodic = false;  // System 是周期体系: 发 "box"
    CUcontext cudaContext = nullptr;
    cudaStream_t stream = nullptr;
    // 模块(dlopen)
    void* handle = nullptr;
    molink_module* module = nullptr;
    std::string manifest;
    molink_status (*bindFn)(molink_module*, const molink_buffer_map*) = nullptr;
    molink_status (*enqueueFn)(molink_module*, molink_stream, const molink_event*, size_t, molink_event*) = nullptr;
    molink_status (*destroyFn)(molink_module*) = nullptr;
    const char* (*lastErrorFn)(const molink_module*) = nullptr;
    // 设备缓冲(在 cudaContext 里)与宿主副本
    float* posDevice = nullptr;
    float* forcesDevice = nullptr;
    double* energyDevice = nullptr;
    double* paramsDevice = nullptr;
    double* tablesDevice = nullptr;
    std::vector<float> hostPos, hostForces;
    std::vector<double> hostParams, hostTables;
    std::vector<std::string> globalNames;
    std::vector<double> globalValues;
    double hostBox[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md §2.7): 宿主上按 d_max 暴力建对表(最小镜像), 只为兜底, 不求快。
    std::vector<std::vector<int>> nbGroupA, nbGroupB;
    std::vector<double> nbCutoff;
    std::vector<int> hostPairs;   // 2·C
    std::vector<int> hostCounts;  // 2·L: (offset, count)
    int* pairsDevice = nullptr;
    int* countsDevice = nullptr;
    size_t pairsDeviceCapacity = 0;  // int 个数
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_HOSTCALCMOLINKFORCEKERNEL_H_*/
