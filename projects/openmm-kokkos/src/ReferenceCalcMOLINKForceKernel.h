#ifndef OPENMM_MOLINK_REFERENCECALCMOLINKFORCEKERNEL_H_
#define OPENMM_MOLINK_REFERENCECALCMOLINKFORCEKERNEL_H_

/* Reference 平台的 CalcMOLINKForceKernel: MOLINKForce 的公共层(docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。
 * 由 P1 的 ReferenceCalcKokkosForceKernel 拆出: 计算部分移入后端(backends/)。
 *
 * 这是登录节点的日常开发/验证路径: 完整走 OpenMM 的 Force -> ForceImpl ->
 * ContextImpl -> kernel 分发, 数值由后端产生, 但不涉及 GPU。
 *
 * 数据通路: 直接借用 ReferencePlatform::PlatformData 的 positions/forces
 * 向量作为非托管 view(零拷贝, OpenMM 内存所有权不变 —— kokkos 设计文档 §2.2)。
 */

#include "MOLINKKernels.h"
#include "MOLINKForce.h"
#include "backends/MolinkReferenceBackend.h"
#include "kokkos/KokkosLifetime.h"
#include "openmm/reference/ReferencePlatform.h"
#include <Kokkos_Core.hpp>
#include <memory>

namespace OpenMM {

class ReferenceCalcMOLINKForceKernel : public CalcMOLINKForceKernel {
public:
    ReferenceCalcMOLINKForceKernel(std::string name, const Platform& platform);
    ~ReferenceCalcMOLINKForceKernel() override;
    void initialize(const System& system, const MOLINKForce& force) override;
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override;
    void copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) override;

private:
    void uploadParameters(const MOLINKForce& force, int first, int last);

    int numAtoms;
    int numParams;
    bool periodic;
    std::unique_ptr<MolinkReferenceBackend> backend;
    // (N, numParams), 按 system 粒子索引
    Kokkos::View<double**, Kokkos::HostSpace> params;
    // 全局槽: 当前值(未绑定的槽为槽默认值)与绑定的 Context 参数名(前 globalNames.size() 个槽)。
    std::vector<double> globalValues;
    std::vector<std::string> globalNames;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_REFERENCECALCMOLINKFORCEKERNEL_H_*/
