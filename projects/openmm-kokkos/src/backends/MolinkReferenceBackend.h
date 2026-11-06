#ifndef OPENMM_MOLINK_REFERENCEBACKEND_H_
#define OPENMM_MOLINK_REFERENCEBACKEND_H_

/* Reference 平台后端接口(docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。
 *
 * 公共层 ReferenceCalcMOLINKForceKernel 把 ReferencePlatform 的 positions/forces 借成非托管 (N,3) view
 * (零拷贝, OpenMM 内存所有权不变), 连同参数 view 与 box 交给后端。后端在 Kokkos host 执行空间
 * (Serial/OpenMP, 由链接的 Kokkos 安装决定)上计算: 力累加进 force view, 能量作为返回值。
 */

#include "kokkos/RestraintOps.h"
#include <Kokkos_Core.hpp>
#include <memory>
#include <string>

namespace OpenMM {

struct MolinkReferenceBindings {
    using HostVec3View = Kokkos::View<double**, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    HostVec3View pos;                                  // (N,3), system 粒子序
    HostVec3View force;                                // (N,3), 累加语义
    Kokkos::View<double**, Kokkos::HostSpace> params;  // (N, numParams), 按 system 粒子索引
    OpenMMKokkos::BoxVectors box;
    bool periodic;
    const double* globals;  // 全局槽的当前值(MOLINKForce::getBackendGlobalSlots 的顺序)
    int numGlobals;
};

class MolinkReferenceBackend {
public:
    virtual ~MolinkReferenceBackend() {
    }
    // 返回能量(includeEnergy=false 时返回值被忽略); 返回前须完成计算(fence)。
    virtual double compute(const MolinkReferenceBindings& b, bool includeForces, bool includeEnergy) = 0;
};

// 按后端名创建; 未知后端抛 OpenMMException。名字与每粒子参数个数须与 MOLINKForce.cpp 的后端表一致。
std::unique_ptr<MolinkReferenceBackend> createMolinkReferenceBackend(const std::string& name);

// 各后端的构造函数(由 createMolinkReferenceBackend 分派)。
std::unique_ptr<MolinkReferenceBackend> createKokkosRestraintReferenceBackend();

} // namespace OpenMM

#endif /*OPENMM_MOLINK_REFERENCEBACKEND_H_*/
